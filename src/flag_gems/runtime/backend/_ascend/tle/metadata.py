# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Storage-only paths. No data kernel is needed to construct these views."""

import torch


def set_default(self):
    # resize_(0) leaves the old storage attached. Use the storage overload
    # which is separate from all FlagGems tensor overloads.
    empty = self.new_empty(0)
    return self.set_(empty.untyped_storage(), 0, (0,), (1,))


def resize_as_(self, the_template, *, memory_format=None):
    if memory_format == torch.preserve_format:
        # The native overload resolves preserve_format from the template.
        from torch._prims_common import suggest_memory_format

        memory_format = suggest_memory_format(the_template)
    return self.resize_(the_template.size(), memory_format=memory_format)


def _indices(self):
    if self.layout != torch.sparse_coo:
        raise NotImplementedError("expected a sparse COO tensor")
    # This key is registered at Autograd. Get the original sparse metadata
    # below that key without allocating or launching a dummy NPU kernel.
    with torch._C._AutoDispatchBelowAutograd():
        return torch.Tensor._indices(self)


def _nested_buffer(op, self, nested_size, nested_strides, offsets):
    # Nested size/stride/offset rows are host metadata. A CPU descriptor
    # never requires the raw CUDA kernel. Do not re-enter a PrivateUse1
    # registration or turn an NPU tensor into a CPU copy.
    if not self.is_cpu:
        raise NotImplementedError(
            "strided nested buffers require native device support"
        )
    return op(self, nested_size.cpu(), nested_strides.cpu(), offsets.cpu())


def _nested_view_from_buffer(self, nested_size, nested_strides, offsets):
    return _nested_buffer(
        torch.ops.aten._nested_view_from_buffer.default,
        self,
        nested_size,
        nested_strides,
        offsets,
    )


def _nested_view_from_buffer_copy(self, nested_size, nested_strides, offsets):
    return _nested_buffer(
        torch.ops.aten._nested_view_from_buffer_copy.default,
        self,
        nested_size,
        nested_strides,
        offsets,
    )
