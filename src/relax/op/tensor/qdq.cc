/*
 * Licensed to the Apache Software Foundation (ASF) under one
 * or more contributor license agreements.  See the NOTICE file
 * distributed with this work for additional information
 * regarding copyright ownership.  The ASF licenses this file
 * to you under the Apache License, Version 2.0 (the
 * "License"); you may not use this file except in compliance
 * with the License.  You may obtain a copy of the License at
 *
 *    http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing,
 * software distributed under the License is distributed on an
 * "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
 * KIND, either express or implied.  See the License for the
 * specific language governing permissions and limitations
 * under the License.
 */

/*!
 * \file src/relax/op/tensor/qdq.cc
 * \brief implements quantize/dequantize operators.
 */

#include "qdq.h"

#include <tvm/ffi/extra/visit_error_context.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/relax/op_attr.h>

#include <utility>

#include "../../transform/utils.h"
#include "../op_common.h"

namespace tvm {
namespace relax {

void QuantizeAttrs::RegisterReflection() {
  namespace refl = tvm::ffi::reflection;
  refl::ObjectDef<QuantizeAttrs>()
      .def_ro("out_dtype", &QuantizeAttrs::out_dtype, "Output data type.")
      .def_ro("axis", &QuantizeAttrs::axis,
              "The output channel axis for channel wise quantization/dequantization. "
              "Default value is -1, which corresponds to the last axis.",
              refl::DefaultValue(-1))
      .def_ro("block_size", &QuantizeAttrs::block_size,
              "Blocked quantization block size along axis. 0 means per-tensor or per-axis.",
              refl::DefaultValue(0));
}

TVM_FFI_STATIC_INIT_BLOCK() { QuantizeAttrs::RegisterReflection(); }

/* relax.quantize */

Expr quantize(Expr data, Expr scale, Expr zero_point, int axis, DLDataType out_dtype,
              int block_size) {
  ffi::ObjectPtr<QuantizeAttrs> attrs = ffi::make_object<QuantizeAttrs>();
  attrs->axis = axis;
  attrs->out_dtype = out_dtype;
  attrs->block_size = block_size;
  static const Op op = Op::Get("relax.quantize");
  return Call(Type::Missing(), op, {std::move(data), std::move(scale), std::move(zero_point)},
              Attrs(attrs));
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef().def("relax.op.quantize", quantize);
}

void CheckBlockedParam(const Call& call, const BlockBuilder& ctx, const TensorType& param_ty,
                       const TensorType& data_ty, int axis, int block_size, int axis_attr,
                       const ffi::String& param_name) {
  if (param_ty->ndim != data_ty->ndim) {
    TVM_FFI_VISIT_THROW(ValueError, call)
        << call->op << ": blocked " << param_name << " must have the same rank as the input, got "
        << param_ty->ndim << " for input rank " << data_ty->ndim;
  }
  if (!param_ty->shape.has_value() || !data_ty->shape.has_value()) return;
  const auto* pshape = param_ty->shape.as<ShapeExprObj>();
  const auto* dshape = data_ty->shape.as<ShapeExprObj>();
  if (pshape == nullptr || dshape == nullptr) return;

  for (int i = 0; i < data_ty->ndim; ++i) {
    if (i == axis) continue;
    if (!ctx->GetAnalyzer()->CanProveEqual(pshape->values[i], dshape->values[i])) {
      TVM_FFI_VISIT_THROW(ValueError, call)
          << call->op << ": blocked " << param_name << " extent at dim " << i
          << " must match the input";
    }
  }

  const auto* scale_extent = pshape->values[axis].as<IntImmObj>();
  const auto* data_extent = dshape->values[axis].as<IntImmObj>();
  if (scale_extent == nullptr || data_extent == nullptr) return;
  int64_t param_extent = ffi::Any(scale_extent->value).cast<int64_t>();
  int64_t input_extent = ffi::Any(data_extent->value).cast<int64_t>();
  int64_t covered =
      block_size > 0 ? (input_extent + static_cast<int64_t>(block_size) - 1) / block_size : 0;
  if (param_extent <= 0 || covered != param_extent) {
    TVM_FFI_VISIT_THROW(ValueError, call)
        << call->op << ": block_size " << block_size << " is invalid for axis " << axis_attr
        << " of extent " << input_extent << " with " << param_name << " extent " << param_extent
        << "; expected ceil(extent / block_size) == " << param_name << " extent";
  }
}

TensorType WithUnknownDtype(const TensorType& input_ty) {
  auto output_ty = ffi::make_object<TensorTypeObj>(*input_ty.get());
  output_ty->dtype = ffi::Optional<PrimType>();
  return TensorType(output_ty);
}

Type InferTypeQuantize(const Call& call, const BlockBuilder& ctx) {
  const auto* attrs = call->attrs.as<QuantizeAttrs>();
  if (attrs->out_dtype != DLDataType{kDLInt, 8, 1} &&
      attrs->out_dtype != DLDataType{kDLUInt, 8, 1} &&
      attrs->out_dtype != DLDataType{kDLInt, 16, 1} &&
      attrs->out_dtype != DLDataType{kDLUInt, 16, 1} &&
      attrs->out_dtype != DLDataType{static_cast<uint8_t>(kDLFloat8_e4m3fn),
                                     static_cast<uint8_t>(8), static_cast<uint16_t>(1)} &&
      attrs->out_dtype != DLDataType{static_cast<uint8_t>(kDLFloat8_e5m2), static_cast<uint8_t>(8),
                                     static_cast<uint16_t>(1)}) {
    TVM_FFI_VISIT_THROW(TypeError, call)
        << "Unsupported output datatype attribute for operation: '" << attrs->out_dtype;
  }

  TensorType input_ty = GetInputTensorType(call, ctx)[0];
  TensorType scale_ty = GetInputTensorType(call, ctx)[1];
  TensorType zp_ty = GetInputTensorType(call, ctx)[2];
  if (input_ty->IsUnknownDtype() || scale_ty->IsUnknownDtype() || zp_ty->IsUnknownDtype()) {
    return WithUnknownDtype(input_ty);
  }
  PrimType input_dtype = input_ty->dtype.value();
  PrimType scale_dtype = scale_ty->dtype.value();
  PrimType zp_dtype = zp_ty->dtype.value();

  // Check input datatype:
  if (input_dtype != PrimType::Float(16) && input_dtype != PrimType::Float(32)) {
    TVM_FFI_VISIT_THROW(TypeError, call)
        << "Unsupported input datatype for operation: " << input_ty->dtype;
  }

  // Check datatype of scale param:
  if (scale_dtype != PrimType::Float(32) && scale_dtype != PrimType::Float(16)) {
    TVM_FFI_VISIT_THROW(TypeError, call)
        << "scale param datatype should be one of [float16, float32], but got " << scale_ty->dtype;
  }

  // Check datatype of zero_point param:
  if (zp_dtype != PrimType::Int(8) && zp_dtype != PrimType::UInt(8) &&
      zp_dtype != PrimType::Int(16) && zp_dtype != PrimType::UInt(16) &&
      zp_dtype != PrimType::Int(32) && zp_dtype != PrimType::UInt(32) &&
      zp_dtype != PrimType::Float(16)) {
    TVM_FFI_VISIT_THROW(TypeError, call)
        << "zero_point param datatype should be one of "
        << "['int8', 'uint8', 'int16', 'uint16', 'int32', 'uint32', 'float16'], "
        << "but got " << zp_ty->dtype;
  }

  // Check that "axis" attribute is not out of range:
  int axis = (attrs->axis < 0) ? (input_ty->ndim + attrs->axis) : attrs->axis;
  if (input_ty->ndim != 0 && (axis < 0 || axis > input_ty->ndim - 1)) {
    TVM_FFI_VISIT_THROW(ValueError, call)
        << "relax.quantize: axis param is out of range (" << attrs->axis << ")";
  }

  auto check_param_size = [&](const TensorType& param_ty, const TensorType& data_ty,
                              ffi::String param_name) {
    const PrimExpr& param_dim = param_ty->GetShape().value()[0];
    const PrimExpr& input_dim = data_ty->GetShape().value()[axis];
    if (!ctx->GetAnalyzer()->CanProveEqual(param_dim, input_dim)) {
      TVM_FFI_VISIT_THROW(ValueError, call)
          << "Size mismatch: " << call->op << ": the input shape at dim " << attrs->axis << " is '"
          << input_dim << "', but size of " << param_name << " param is '" << param_dim << "'";
    }
  };

  auto is_scalar_or_singleton_vector = [&](const TensorType& param_ty) {
    if (IsScalarTensor(param_ty)) return true;
    if (param_ty->shape.has_value() && param_ty->shape.value()->IsInstance<ShapeExprObj>()) {
      const auto& values = param_ty->shape.as<ShapeExprObj>()->values;
      if (!values.empty()) {
        return std::all_of(values.begin(), values.end(), [&](const PrimExpr& dim) {
          return ctx->GetAnalyzer()->CanProveEqual(dim, 1);
        });
      }
    }
    return false;
  };

  if (attrs->block_size < 0) {
    TVM_FFI_VISIT_THROW(ValueError, call)
        << "relax.quantize: block_size must be non-negative, got " << attrs->block_size;
  }
  if (attrs->block_size > 0 && input_ty->ndim == 0) {
    TVM_FFI_VISIT_THROW(ValueError, call)
        << "relax.quantize: blocked quantization requires a non-scalar input";
  }
  if (input_ty->ndim == 0) {
    // A scalar input has no channel axis and only supports per-tensor quantization.
    if (!is_scalar_or_singleton_vector(scale_ty) || !is_scalar_or_singleton_vector(zp_ty)) {
      TVM_FFI_VISIT_THROW(ValueError, call)
          << "relax.quantize: scale and zero_point must be scalar or singleton tensors for "
             "rank-0 input";
    }
  } else if (attrs->block_size > 0) {
    if (!is_scalar_or_singleton_vector(scale_ty)) {
      CheckBlockedParam(call, ctx, scale_ty, input_ty, axis, attrs->block_size, attrs->axis,
                        "scale");
    }
    if (!is_scalar_or_singleton_vector(zp_ty)) {
      CheckBlockedParam(call, ctx, zp_ty, input_ty, axis, attrs->block_size, attrs->axis,
                        "zero_point");
    }
  } else {
    // Check size matching of scale/zp params with input shape at dim = attrs->axis.
    if (!is_scalar_or_singleton_vector(scale_ty)) check_param_size(scale_ty, input_ty, "scale");
    if (!is_scalar_or_singleton_vector(zp_ty)) check_param_size(zp_ty, input_ty, "zero_point");
  }

  auto output_ty = ffi::make_object<TensorTypeObj>(*input_ty.get());
  output_ty->dtype = PrimType(attrs->out_dtype);
  return TensorType(output_ty);
}

TVM_FFI_STATIC_INIT_BLOCK() {
  OpDef("relax.quantize")
      .signature(sig::arg("data", "The input tensor."),
                 sig::arg("scale", "The quantization scale of the output tensor."),
                 sig::arg("zero_point", "The quantization zero_point of the output tensor."),
                 sig::call_attrs<QuantizeAttrs>())
      .set_attr(tvm::relax::op_attr::kInferTypeWithBuilder, InferTypeQuantize)
      .set_attr(tvm::relax::op_attr::kPurity, true);
}

/* relax.dequantize */

Expr dequantize(Expr data, Expr scale, Expr zero_point, int axis, DLDataType out_dtype,
                int block_size) {
  ffi::ObjectPtr<QuantizeAttrs> attrs = ffi::make_object<QuantizeAttrs>();
  attrs->axis = axis;
  attrs->out_dtype = out_dtype;
  attrs->block_size = block_size;
  static const Op op = Op::Get("relax.dequantize");
  return Call(Type::Missing(), op, {std::move(data), std::move(scale), std::move(zero_point)},
              Attrs(attrs));
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef().def("relax.op.dequantize", dequantize);
}

Type InferTypeDequantize(const Call& call, const BlockBuilder& ctx) {
  const auto* attrs = call->attrs.as<QuantizeAttrs>();
  if (attrs->out_dtype != DLDataType{kDLFloat, 16, 1} &&
      attrs->out_dtype != DLDataType{kDLFloat, 32, 1}) {
    TVM_FFI_VISIT_THROW(TypeError, call)
        << "Unsupported output datatype attribute for operation: " << attrs->out_dtype;
  }

  TensorType input_ty = GetInputTensorType(call, ctx)[0];
  TensorType scale_ty = GetInputTensorType(call, ctx)[1];
  TensorType zp_ty = GetInputTensorType(call, ctx)[2];
  if (input_ty->IsUnknownDtype() || scale_ty->IsUnknownDtype() || zp_ty->IsUnknownDtype()) {
    return WithUnknownDtype(input_ty);
  }
  PrimType input_dtype = input_ty->dtype.value();
  PrimType scale_dtype = scale_ty->dtype.value();
  PrimType zp_dtype = zp_ty->dtype.value();

  // Check input datatype:
  if (input_dtype != PrimType::Int(8) && input_dtype != PrimType::UInt(8) &&
      input_dtype != PrimType::Int(16) && input_dtype != PrimType::UInt(16) &&
      input_dtype != PrimType::Int(32) &&
      input_dtype != PrimType(DLDataType{static_cast<uint8_t>(kDLFloat8_e4m3fn),
                                         static_cast<uint8_t>(8), static_cast<uint16_t>(1)}) &&
      input_dtype != PrimType(DLDataType{static_cast<uint8_t>(kDLFloat8_e5m2),
                                         static_cast<uint8_t>(8), static_cast<uint16_t>(1)}) &&
      input_dtype != PrimType::Float(16) && input_dtype != PrimType::Float(32)) {
    TVM_FFI_VISIT_THROW(TypeError, call)
        << "Unsupported input datatype for operation: " << attrs->out_dtype;
  }

  // Check datatype of scale param:
  if (scale_dtype != PrimType::Float(32) && scale_dtype != PrimType::Float(16)) {
    TVM_FFI_VISIT_THROW(TypeError, call)
        << "scale param datatype should be one of [float16, float32], but got " << scale_ty->dtype;
  }

  // Check datatype of zero_point param:
  if (zp_dtype != PrimType::Int(8) && zp_dtype != PrimType::UInt(8) &&
      zp_dtype != PrimType::Int(16) && zp_dtype != PrimType::UInt(16) &&
      zp_dtype != PrimType::Int(32) && zp_dtype != PrimType::UInt(32) &&
      zp_dtype != PrimType::Float(16)) {
    TVM_FFI_VISIT_THROW(TypeError, call)
        << "zero_point param datatype should be one of "
        << "['int8', 'uint8', 'int16', 'uint16', 'int32', 'uint32', 'float16'], "
        << "but got " << zp_ty->dtype;
  }

  // Check that "axis" attribute is not out of range:
  int axis = (attrs->axis < 0) ? (input_ty->ndim + attrs->axis) : attrs->axis;
  if (input_ty->ndim != 0 && (axis < 0 || axis > input_ty->ndim - 1)) {
    TVM_FFI_VISIT_THROW(ValueError, call)
        << "relax.dequantize: axis param is out of range (" << attrs->axis << ")";
  }

  auto check_param_size = [&](const TensorType& param_ty, const TensorType& data_ty,
                              ffi::String param_name) {
    const PrimExpr& param_dim = param_ty->GetShape().value()[0];
    const PrimExpr& input_dim = data_ty->GetShape().value()[axis];
    if (!ctx->GetAnalyzer()->CanProveEqual(param_dim, input_dim)) {
      TVM_FFI_VISIT_THROW(ValueError, call)
          << "Size mismatch: " << call->op << ": the input shape at dim " << attrs->axis << " is '"
          << input_dim << "', but size of " << param_name << " param is '" << param_dim << "'";
    }
  };

  auto is_scalar_or_singleton_vector = [&](const TensorType& param_ty) {
    if (IsScalarTensor(param_ty)) return true;
    if (param_ty->shape.has_value() && param_ty->shape.value()->IsInstance<ShapeExprObj>()) {
      const auto& values = param_ty->shape.as<ShapeExprObj>()->values;
      if (!values.empty()) {
        return std::all_of(values.begin(), values.end(), [&](const PrimExpr& dim) {
          return ctx->GetAnalyzer()->CanProveEqual(dim, 1);
        });
      }
    }
    return false;
  };

  if (attrs->block_size < 0) {
    TVM_FFI_VISIT_THROW(ValueError, call)
        << "relax.dequantize: block_size must be non-negative, got " << attrs->block_size;
  }
  if (attrs->block_size > 0 && input_ty->ndim == 0) {
    TVM_FFI_VISIT_THROW(ValueError, call)
        << "relax.dequantize: blocked quantization requires a non-scalar input";
  }
  if (input_ty->ndim == 0) {
    // A scalar input has no channel axis and only supports per-tensor quantization.
    if (!is_scalar_or_singleton_vector(scale_ty) || !is_scalar_or_singleton_vector(zp_ty)) {
      TVM_FFI_VISIT_THROW(ValueError, call)
          << "relax.dequantize: scale and zero_point must be scalar or singleton tensors for "
             "rank-0 input";
    }
  } else if (attrs->block_size > 0) {
    if (!is_scalar_or_singleton_vector(scale_ty)) {
      CheckBlockedParam(call, ctx, scale_ty, input_ty, axis, attrs->block_size, attrs->axis,
                        "scale");
    }
    if (!is_scalar_or_singleton_vector(zp_ty)) {
      CheckBlockedParam(call, ctx, zp_ty, input_ty, axis, attrs->block_size, attrs->axis,
                        "zero_point");
    }
  } else {
    // Check size matching of scale/zp params with input shape at dim = attrs->axis.
    if (!is_scalar_or_singleton_vector(scale_ty)) check_param_size(scale_ty, input_ty, "scale");
    if (!is_scalar_or_singleton_vector(zp_ty)) check_param_size(zp_ty, input_ty, "zero_point");
  }

  auto output_ty = ffi::make_object<TensorTypeObj>(*input_ty.get());
  output_ty->dtype = PrimType(attrs->out_dtype);
  return TensorType(output_ty);
}

TVM_FFI_STATIC_INIT_BLOCK() {
  OpDef("relax.dequantize")
      .signature(sig::arg("data", "The input tensor."),
                 sig::arg("scale", "The quantization scale of the input tensor."),
                 sig::arg("zero_point", "The quantization zero_point of the input tensor."),
                 sig::call_attrs<QuantizeAttrs>())
      .set_attr(tvm::relax::op_attr::kInferTypeWithBuilder, InferTypeDequantize)
      .set_attr(tvm::relax::op_attr::kPurity, true);
}

}  // namespace relax
}  // namespace tvm
