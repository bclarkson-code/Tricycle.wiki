_This page is still under development_

At this point, we have a model and a dataset so all that remains is to
start training. The process of training a deep learning model can be split
into 3 main peices: the forward pass, the backward pass and the weight update.

## Forward pass
The forward pass is pretty simple. We choose a batch of inputs and pass them
through the model. Because we're using Tricycle, this means that every
operation is tracked by the automatic differentiation engine. The final output
is an array the same size as our input, but with an extra dimension. The length
of this dimension is the same as the number of unique tokens in our tokeniser.

If we passed in a `32 x 1024` array as our input, and we had 50,000 unique
tokens in our tokeniser, we would get an array of size `32 x 1024 x 50000`
as an output.

This means that each input token has a corresponding array in the output.
Because this array is the same length as the number of tokens in our tokeniser,
we can think of each of these arrays as a score assigned to each possible
token where a larger score corresponds to the model thinking that a given
token has a larger probability of coming next.

If we had a fully trained model, we could simply choose the largest value in
each of these arrays and generate a prediction for the next token. In fact,
we only really care about the prediction for the final token (because all of
the other predictions correspond to tokens the we already know the correct
value for because we passed them into the model.

This means that we can select the token that has the highest score from the
final array in the output, append it to our input tokens and repeat. This is
how we generate new text with a language model! It is also why models like
ChatGPT, Claude and Gemini (if any recruiters from OpenAI, Anthropic and
Deepmind are reading, I'm open to opportunities, so HMU) produce outputs
word-by-word. They can only generate outputs a single token at a time.

## Backwards pass
Generating text from a language model is great, but it isn't very helpful if
the model isn't trained. For this, we need to figure out how to adjust the
model weights to produce the outputs that we want.

A good place to start is with a function called a loss function. A loss
function is just a way of measuring how correct our model outputs are. There
are a lot of different ways that we can do this but in our case, because we
are trying to select a category, a loss function that works quite well is
cross entropy.

You can find the full implementation of cross entropy in `src/tricycle/loss.py`
but at a high level, we pass in our array of scores for each token, as
well as the correct token, and it tells us how good the predictions were in
the form of a single number. A higher number means a worse prediction and a
0 is a perfect prediction.

One way to think about our loss is that it is the result of taking our input,
passing it through a load of `Op`s (some of which also involve weights), and
eventually producing our loss. This means that, in mathematical terms, the loss
is a (very complex) function of the inputs and weights.

Because every `Op` in Tricycle is differentiable, we're able to differentiate
our loss w.r.t each of the weights in the network and this turns out to be a
really powerful idea, thanks to a theorem from vector calculus.

### Deriving Backpropagation
Suppose we have some function that takes several inputs and returns a single
output:

$$f(x_1, x_2, ..., x_n):  \mathbb{R}^n \rightarrow \mathbb{R}$$

If this function has only 2 inputs, we can plot it with $x_1$ on the x axis,
$x_2$ on the y axis and $f(x_1,x_2)$ on the z axis to get a 2d surface (manifold). For example:

$$f(x_1,x_2) = \frac{x_1^2 + x_2^2}{20} - \frac{\cos{(3x_1 + 3x_2)}}{4}$$

Looks like this:

https://github.com/user-attachments/assets/0c19af21-9e3f-4d35-ac3a-71d53a980463
