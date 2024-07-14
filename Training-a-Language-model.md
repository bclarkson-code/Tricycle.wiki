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

We can always write our loss function as a function that takes several inputs and returns a single
output:

$$f(x_1, x_2, ..., x_n):  \mathbb{R}^n \rightarrow \mathbb{R}$$

If this function has only 2 inputs, we can plot it with $x_1$ on the x axis,
$x_2$ on the y axis and $f(x_1,x_2)$ on the z axis to get a 2d surface (manifold). For example:

$$f(x_1,x_2) = \frac{x_1^2 + x_2^2}{20} - \frac{\cos{(3x_1 + 3x_2)}}{4}$$

Looks like this:

https://github.com/user-attachments/assets/0c19af21-9e3f-4d35-ac3a-71d53a980463

This works in higher dimensions too (but it is much harder to draw).

The idea in vector calculus is that, for a given point on the surface, the direction that most points
downhill is given by:

$$-\nabla f = \left (-\frac{\partial f}{\partial x_1}, -\frac{\partial f}{\partial x_2} \right )$$

For our example above, this would be:

$$\left ( \frac{x}{10} + \frac{3}{4}\sin(3x+3y), \frac{y}{10} + \frac{3}{4}\sin(3x+3y) \right )$$

This also means that, if we want to reduce the output of our function, we can adjust all of
our inputs as follows:

$$x_i \rightarrow x_i - \lambda \frac{\partial f}{\partial x_i}$$

Where \lambda is a small number called the learning rate.

The reason this is useful is that, if our loss function measures the error, given some inputs and weights, we can reduce the loss by adjusting each weight by:

$$w_i \rightarrow w_i - \lambda \frac{\partial \texttt(loss)}{\partial w_i}$$

This is the simplest form of the backpropagation algorithm. Because calling `.backward` on the loss
calculates the derivative for each weight, we can adjust each weight according to its derivative
and decrease the loss.

After doing this for a while, when we put in an output, our model _should_ output somethign close to
the correct answer. The longer we do this process, the better the model becomes (with diminishing returns).

## Weight updates

For training GPT-2, we use an improved version of backpropagation called the [AdamW](https://github.com/bclarkson-code/Tricycle/blob/main/src/tricycle/optimisers.py#L85) optimiser but the core of the algorithm remains the same.
If you read through the code you'll find that AdamW just adds some extra terms that correct a few issues
with basic backpropagation (also known as [Stochastic Gradient Descent](https://github.com/bclarkson-code/Tricycle/blob/main/src/tricycle/optimisers.py#L16)).

We don't need to update the weights for every forward and backward pass, and we usually don't want to. Instead
if we put many datapoints into the model and average the gradients from each of them, we get much better performance.
There is a tradeoff here however. More datapoints gives better performance but only to a point because. Fewer datapoints
give worse estimates and are a bit slower (updating weights takes time after all) but can function as a regulariser (which can 
improve performance in some cases). The exact number of forward and backward passes will depend on your model and dataset
but, for GPT-2, OpenAI said that they used ~500k tokens for each batch (group of datapoints).

Given that each input contains 1024 tokens, we get:

$$500,000 / 1024 \approx 488$$

Given that using powers of 2 is common in deep learning because it makes distributing workloads (both across devices 
and on a single GPU) easier, I'm assuming that they actually used $512 = 2^9$ datapoints for each data update.

## Batching
As mentioned previously, training is faster for our model if we pass multiple datapoints through our model at once. However, for GPT-2 (124M),
the amount of memory needed for a forward and backward pass is pretty big. After some experimentation, I found that the largest number of datapoints I can pass through at the same time (called the mini-batch size) on my RTX 3090 is 4. 

Astute readers will have noticed that this is less than 512. To match OpenAI, we need to perform 128 forward and backward passes (called gradient accumulation steps) with 4 inputs each time to get to 512 (called the batch size). In `train_smol_gpt.py` I did this as follows:

```python
batch_loss = 0

# perform several forward and backward passes before doing a gradient
# update to increase the effective batch size
for _ in range(config.gradient_accumulation_steps):
    inputs, outputs = next(train_dataloader)
    assert isinstance(inputs, Tensor)
    assert isinstance(outputs, Tensor)
    if CUPY_ENABLED:
        inputs = inputs.to_gpu(config.device_idx)
        outputs = outputs.to_gpu(config.device_idx)

    # forward and backward pass
    logits = model(inputs)
    loss = loss_fn(outputs, logits)
    batch_loss += loss.array / config.gradient_accumulation_steps
    loss.backward()

# Use the optimiser to update weights
model.update(optimiser)
```

## Learning rate schedule
As mentioned previously, we need to choose the amount by which we adjust each weight during our weight updates with a parameter
called a learning rate.

You can absolutely just leave this as a constant throughout training but you can usually get better performance by adjusting it.
At the start of training, when your model isn't very good, you usually want to explore the loss surface quite a bit so that
you find a section that corresponds to good performance. Once you've found one of these high performance regions however,
you want to reduce your learning rate to hone in on the high performance region.

Also, if you start your training with a large learning rate immediately, you can end up with some instability (e.g losses exploding
to infinity) so there is often a 'warmup' period where the learning rate is ramped up from 0 to your starting learning rate.

For language models, the industry (as far as I know) has coalesced around a short period of linear increase for a warmup and then
a decrease following a cosine decay. To train GPT-2 I used this schedule and it looks like this:

![learning_rate_graph](https://github.com/user-attachments/assets/f1c9179d-fd27-485f-9891-305d3c523f95)

I ~~stole~~ took the starting learning rate, final learning rate and warmup proportion from Andrej Karpathy's [llm.c](https://github.com/karpathy/llm.c/tree/master). If I had more resources, it might have been worth doing some exploration
for parameters that work well for my particular setup but unfortunately, my time on this earth is limited and I 
don't have many GPUs.

## Number of steps
How much data should we train with? In the original GPT-2 paper, they say that their model was trained on 8 million documents.
In Fineweb, each document has the order of 1000 tokens on average (to the nearest power of 10). This gives use a (very) rough estimate
of $$8 \times 10^6 \times 1000 \approx 10^10$$ tokens. This is ~10Bn tokens.

However, since GPT-2 came out, the [Chinchilla](https://arxiv.org/abs/2203.15556) paper came out which suggests that we should use significantly fewer tokens. In their paper, they present 3 different methods for determining the number of tokens you need for a model. Method 3 which was the main focus of the paper has been shown to have [some issues](https://arxiv.org/abs/2404.10102). Instead, I prefer method 2. 

For method 2, the authors train a large number of transformers, but fix the number of operations (FLOPS) that they perform. Because FLOPS is a function of both how big your model is an how long you train it for, this means that larger models were trained for fewer tokens and
smaller models were trained for more.

They find that, for a fixed number of flops, there is an optimal number of tokens to train with. They don't actually give the
formula for calculating this but they do give us some numbers that we can use to calculate it.

Working through the maths (and estimating FLOPS to be $$6\times \texttt{parameters} \times \texttt{tokens}$$, I reverse engineered their calculation to be:

$$\texttt{tokens} = (6\exp(c)\texttt{parameters})^{\frac{1}{1-m}}$$

Where $m$ and $c$ are estimated by fitting a linear regression to the values provided in the paper. More succinctly, this reduces to roughly:

$$\texttt{tokens} = 8.629\times\texttt{parameters}^{1.0409}$$

For our 124M parameter model, this becomes 2.293 Bn Tokens or ~2.3 Bn Tokens. This is around a quarter of what OpenAI used. In the interest of time, I chose to train for the smaller 2.3Bn token dataset size. If Tricycle is optimised further in the future (with multi gpu support?) I might retrain the model for the full 10Bn tokens and see what loss we get. This is equivalent to 4373 total steps. I've added a little utility
in `src/tricycle/utils.py` that calculates the chinchilla optimal number of steps and tokens for any model, should you want to try training a different GPT.

## Validation
It is possible that there is some systematic problem with our dataset that means that a model trained on it will not generalise. To check for this, before training, we split our dataset into two pieces. Most of the dataset is used for training (called the training dataset) but some if it is used for checking that our model is actually working correctly (called the validation dataset). Every 250 steps, we test our model on some of the validation dataset and record how the loss changes throughout training. If our validation loss starts increasing, then our model has overfitted on our training dataset and is learning the noise in the dataset rather than the underlying pattern.

Running validation takes time so we don't want to do it too often, but equally we want to know if there are any issues as soon as possible so I felt that a good balance would be every 100 steps.

When I ran validation, I also saved some generated text, given some of the validation dataset as a prompt. Finally, if the validation is the best validation loss we've seen, then we save the model to disk.

## Tracking
It is generally a good idea to record what is going on during training. An open source tool I like to use for this is [MLFlow](https://mlflow.org/). Whenever we measure something (loss, validation loss, learning rate, sample generated text) we log it to MLFlow to look at later. I expose the MLFlow UI over my local network which lets me monitor training runs on every device on my network.

## Results
After 68 hours of training the loss graph looks like this:
![loss_curve](https://github.com/user-attachments/assets/02e6c7e0-1689-47d2-8718-4764fa97ce21)

The best validation loss was a respectable 3.61 (perplexity of 37.0). The resulting model certainly isn't perfect but it can produce (mostly) coherent english.

Given the prompt "Here is my favourite limerick: there once was a man from nantucket" it responded:

> He’s so beautiful that her mother didn’t have a man who wasn’t even born a single. Now he’s not only a woman from nancy. It’s his father-in-law and his riches. I know that he’s his role. It’s a handsome man because he’s a man. It’s his mother-in-law. He’s a very, very, very good person at the same time.
> Like that character.
> All of our stories go out of our mouths.

More work is clearly needed, but for a language model built completely from scratch, I'd argue that this is not bad!


