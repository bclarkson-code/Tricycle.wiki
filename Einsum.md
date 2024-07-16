Tricycle makes use of (in my opinion underutilised) einsum operations.
Einsum is a generalisation of a large number of matrix operations.

You can use it by assigning each axis in your matrices a letter of the
alphabet (called an index). You can define the operation you want to perform
by simply listing the indices you want in your inputs and output, separated by
an arrow.

For example, you can define the transpose of a 2d tensor as follows:

```python
from tricycle.einsum import Einsum
from tricycle.tensor import Tensor

a = Tensor([[1,2],[3,4]])
print(Einsum("ij->ji")(a)) # Output: Tensor([[1. 3.], [2. 4.]], name=einsum ij->ji)
```

Here, we use einsum to swap indices i and j: a transpose.

There are only two rules to remember with einsum:

- If an index does not appear in the output, any inputs that contain it
  will be summed along that axis:

  ```python
  print(Einsum("ij->i")(a)) # Tensor([3. 7.], name=einsum ij->i)
  ```

- If an index appears in more than one input, the tensors will be multiplied
  along that axis

  ```python
  b = Tensor([[5,6],[7,8])
  print(Einsum("ij,jk->ik")(a,b)) # Tensor([[19. 22.], [43. 50.]], name=einsum ij,jk->ik)
  ```

For example:

## Summing along an axis

https://github.com/bclarkson-code/Tricycle/assets/57139598/c575c958-19ed-4406-8a1b-d2390663ba96

## Sum of an entire tensor

https://github.com/bclarkson-code/Tricycle/assets/57139598/efbb5eaa-656c-40e5-a32d-b0f5e7bd28f5

## Transpose

https://github.com/bclarkson-code/Tricycle/assets/57139598/f8b35a6b-f102-44f1-a7cd-b6b2e765f275

## Matrix multiplication

https://github.com/bclarkson-code/Tricycle/assets/57139598/1ed18428-11de-4990-a0f4-12d1310d6898

Because every `Op` in Tricycle needs a derivative, we need to figure out what the
derivative of `Einsum` is. I was worried that this would be complex but
thankfully, if you sit down and go through the
maths (index notation is really helpful here) it turns out to be pretty simple:
Just follow these two rules:

- Swap the indices for the input and output
- Replace the original input with your current derivative

For example, the derivative of a transpose works like this:

```python
# forward operation
y = Einsum('ij->ji')(a)

# swap the input with the current grad (a grid of ones in this case)
grad = Tensor(np.ones_like(y))

# swap the indices
derivative = Einsum('ji->ij')(grad)
```

And for a more complex operation (a dense layer on a 4d input) like this:

```python
# forward operation
input = Tensor(np.random.random((5, 4, 3, 2)))
weights = Tensor(np.random.random((3,6)))
y = Einsum('zxTb,bW->zxTW')(inputs, weights)

grad = to_tensor(np.ones_like(y))

# swap the indices + replace inputs
derivative = Einsum('zxTb,zxTW->bW')(inputs, grad)
```

This little trick significantly simplifies code, as well as reducing the
amount of maths I had to do to implement different operations.

This is all we need to [build a simple neural network](https://github.com/bclarkson-code/Tricycle/wiki/building-a-simple-neural-network)