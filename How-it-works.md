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

But on their own, Tensors are not very useful. To train a language model, we need to add some more features:

- [Automatic Differentiation](https://github.com/bclarkson-code/Tricycle/wiki/Automatic-Differentiation)
- [Einsum](https://github.com/bclarkson-code/Tricycle/wiki/Einsum)
- [Building a simple neural network](https://github.com/bclarkson-code/Tricycle/wiki/building-a-simple-neural-network)
- [Optimisations](https://github.com/bclarkson-code/Tricycle/wiki/optimisations)
- [Building a Language model](https://github.com/bclarkson-code/Tricycle/wiki/building-a-language-model)
- [Building a Dataset](https://github.com/bclarkson-code/Tricycle/wiki/building-a-dataset)
- [Training a Language model](https://github.com/bclarkson-code/Tricycle/wiki/training-a-language-model)


