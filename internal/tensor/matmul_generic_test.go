//go:build !(arm64 || amd64) || purego

package tensor

// archKernels are the kernels of the machine's architecture: none here, where
// matmulFast is matmulBlocked (matmul_generic.go).
var archKernels []matmulKernel
