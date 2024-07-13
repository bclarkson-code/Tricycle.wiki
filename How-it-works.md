Tricycle code centers around objects called `Tensors`. A `Tensor` is a wrapper around a Numpy array that adds some extra features:

```python
from tricycle.tensor import to_tensor

tensor = to_tensor([1,2,3])
print(tensor) # Output: Tensor([1. 2. 3.])
```

You can do a lot of things with a tensor

```python
from tricycle.functions import Softmax

a = to_tensor([1,2,3])
b = to_tensor([4,5,6])

# addition
print(a + b) # Output: Tensor([5. 7. 9.], name=badd)

# comparison
print(a < b) # Output: Tensor([ True  True  True])

# more complex functions
print(Softmax()(a)) # Output: Tensor([0.09003057 0.24472848 0.66524094], name=softmax)

```

From this foundation, we can build all the way up to a large language model as
follows:
[Automatic Differentiation](https://github.com/bclarkson-code/Tricycle/wiki/automatic_differentiation)
- [Automatic Differentiation](#docs/automatic_differentiation.md)
- [Einsum](#docs/einsum.md)
  - [Summing along an axis](#summing-along-an-axis)
  - [Sum of an entire tensor](#sum-of-an-entire-tensor)
  - [Transpose](#transpose)
  - [Matrix multiplication](#matrix-multiplication)
- [Building a simple neural network](#building-a-simple-neural-network)
- [Optimisations](#optimisations)
  - [Batching](#batching)
  - [GPU](#gpu)
  - [Fusing](#fusing)
  - [Other optimisations](#other-optimisations)
    - [Inplace tensor updates](#inplace-tensor-updates)
    - [Mathematical optimisations](#mathematical-optimisations)
    - [Hardware optimisations](#hardware-optimisations)
- [Building a Language model](#building-a-language-model)
  - [Input block](#input-block)
  - [Transformer Block](#transformer-block)
  - [Attention Block](#attention-block)
  - [MLP Block](#mlp-block)
  - [Output](#output)


