# CUDA compatibility

[Project home](../README.md) / [Documentation](README.md) / CUDA compatibility

Compatibility is specific to the execution path and application operations.
Glimmer does not implement the complete CUDA stack, and its two preload
libraries are not interchangeable.

## Reference environment

The CUDA and framework examples have been exercised on a Linux NVIDIA V100
(compute capability 7.0) with CUDA 12.6. Recorded PyTorch smoke runs used driver
560.35.05, Python 3.10.12, PyTorch 2.12.1+cu126 and cuDNN 9.10.2.
This is a reference configuration, not a minimum-driver requirement or a
certification of every operation in those packages. It does not certify an
untested checkout or a different environment.

The PyTorch example keeps its package selections in
[requirements-cu126.txt](../examples/framework_workloads/pytorch_smoke/requirements-cu126.txt)
and [requirements-cu132.txt](../examples/framework_workloads/pytorch_smoke/requirements-cu132.txt).
An available setup profile is not evidence of GPU or framework coverage.
Host-only scheduling and control tests do not require a CUDA device.

## Launch-admission preload

Library: `libglimmer_cuda_interceptor.so`. Service: `glimmer_control_service`.

- Covered Runtime/Driver kernel launches can acquire shared scheduling leases;
  CUDA contexts and execution remain in the application process.
- Allocation examples exercise ordinary, stream-ordered/pool, managed and
  pitched allocations, memory copies, events and multiple streams. Accounting
  is limited to the intercepted paths and their supported lifetimes.
- The priority demo uses CUDA Runtime and cuBLAS operations. The PyTorch example
  exercises MLP inference/training, with optional CNN workloads. These are
  bounded workloads, not blanket cuBLAS, cuDNN or PyTorch compatibility claims.
- Admission of a graph replay does not provide scheduling between its nodes.
  Running ordinary kernels cannot be interrupted by launch priority.

Use the [CUDA workload matrix](../examples/cuda_workloads/README.md) and
[PyTorch example](../examples/framework_workloads/pytorch_smoke/README.md) for
the actual programs and configuration. A dynamically loaded wrapper does not
prove that every framework lookup or launch path reaches it. Static linkage,
different symbol aliases and different library versions need separate checks.

## Centralized execution frontend

Library: `libglimmer_execution_interceptor.so`. Service: `glimmer_execution_service`.
Both are explicit build options; the service owns GPU resources.

Implemented routes include bounded Driver/Runtime memory, copy, stream, event,
module and kernel operations, plus selected cuBLAS/cuBLASLt operations.
cuDNN and NCCL adapters depend on separately selected SDKs; NCCL execution also
requires explicit build-time and runtime activation. API signatures, descriptor
forms, data types, memory provenance and asynchronous lifetimes restrict these
routes. Their presence does not imply full library or framework support.

Use matching frontend/service builds and the authenticated connection described
in [Usage](USAGE.md#centralized-execution). Do not reuse launch-admission settings
or assume an unsupported request falls back to execution in the application.
Cross-process resources, multi-GPU operation and arbitrary third-party CUDA
extensions are not generally qualified by the single-device examples.

## Cooperative execution and kernel replacements

Cooperative control applies to eligible transformed kernels and selected
replacements, not arbitrary native vendor kernels. Binary-mapped variants are
restricted to exact qualified images, ABIs, shapes and devices; the
launch-admission binary mappings require compute capability 7.0. The
launch-admission path's own FP32 SGEMM and cuBLASLt replacement accepts 7.0 and
8.0 and rejects other devices. On an A100 (8.0), its GPU tests pass with the
default three worker blocks: pooled retreat and resume, and correct public
SGEMM and cuBLASLt results with the expected calls replaced. Performance and
whole-device participation were not measured there.

In the BERT example's qualification on that A100, training replaced the
expected 432 SGEMM and 216 cuBLASLt calls, and ONNX inference ran unchanged.
The training loss and gradients met the fixed native tolerance. The owned
kernel does not reproduce A100 cuBLAS summation order, and some logits and
updated parameters exceeded that tolerance; native runs that select other
cuBLAS algorithms exceed it by a similar amount, on varying tensors. On 8.0
those tensors must therefore stay within 1.5 times the largest deviation of
three native control runs from the same qualification, each with a different
`CUBLAS_WORKSPACE_CONFIG`. Each statistic is bounded by its largest control
value, and the start and end logits share one bound; see
[training_comparison.py](../examples/framework_workloads/bert/training_comparison.py).
On 7.0 the fixed tolerance still applies to every tensor. Whole-device
participation and performance were not measured for BERT.

The owned SGEMM accepts the standard BERT training profile (2 x 384 tokens)
and an opt-in heavy profile (4 x 384 tokens, `--training-profile heavy`). The
qualifications of both profiles passed on the A100 with the three-control
criterion. The heavy profile is not qualified on a V100 (7.0).

In the BERT priority handoff on that A100, the low-priority training stopped
partway through owned SGEMM launches and resumed after native ONNX kernels ran,
and its final tensors were bitwise identical to its solo cooperative run. On
the standard profile, the 9216-tile launch that releases the single inference
run ends about 6.3 ms later, just before the inference's first request, so the
verifier rejects that run. The handoff runner therefore uses the heavy profile
on an A100 unless `--training-profile` is given (the standard profile on a
V100), and requires a native reference with the same profile. With those
defaults, the profiled, diagnostic-only handoff passed the verifier: a request
arriving 7.2 ms after a launch computed its first tile stopped it at tile 13219
of 18432. The standard profile also passed with 20 periodic inference requests
(`--high-workload periodic --high-timeline-boundary fixed-inventory`), run with
the application source before the heavy profile was added. Neither makes a
performance or whole-device claim.

The private CUTLASS GEMM provider has one image for compute capability 7.0 and
one for 8.0; every other device is rejected. Both use strict FP32 or FP16 SIMT
arithmetic without tensor cores. The 8.0 image stages FP32 operands with
asynchronous copies and keeps the 7.0 kernel ABI and tile shapes. On an A100
(8.0), the provider GPU tests pass with both images: exact-oracle results,
partial retreat and resume, and the sharded signal layout. Randomized FP32 and
FP16 cases produce bitwise-identical results from the two images and stay
within the strict FP32 forward-error bound, as cuBLAS does. Whole-device
participation, performance, application workloads and the qualified split-K
profiles were not evaluated on 8.0.

Correct output, actual replacement selection, pause/resume behavior and
whole-device participation are different properties. A successful numerical
test or a large worker count does not establish the others. No general speedup,
latency bound or full-device saturation is promised.

## Deployment limits

- Linux is the supported platform. GPU execution requires compatible NVIDIA
  hardware, driver and libraries for the selected application.
- Preload interception and software quotas are not hardware isolation for
  mutually untrusted tenants.
- Unknown API/ABI paths must not be assumed to fall back safely. A successful
  build or startup is not complete application validation.
- Tests for one frontend, SDK or GPU do not qualify another. Before deployment,
  check complete application results, error paths and cleanup in the intended
  configuration; see [Testing](TESTING.md).
