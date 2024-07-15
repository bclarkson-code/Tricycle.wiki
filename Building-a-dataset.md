Now we've built a model, the next stage is to build a dataset. Because we are
building a language model, we'll start with a bunch of text data.

## Data Collection
For training GPT-2 we need a massive amount of text data. The way this is
primarily collected is with a web-scraper that explores the public internet
and stores the content of pages that it visits. This data is often combined
with data from other sources (e.g every book and academic paper ever written).

Unfortunately, a lot of this data is bad. As I am sure the reader is well
aware, there is a lot of content on the internet that you probably don't want
in your model. This includes NSFW content, but also includes things like
long strings of random data or multiple copies of the same text. To fix this,
datasets are almost always passed through a variety of different filters.

The stated goal of this project was to built a language model completely from
scratch. Maybe this means that I should have built and cleaned a dataset
myself but, in interest of time, I've decided that it isn't cheating to use
a dataset built by someone else.

As far as I can tell, the best dataset of web data for our model is
[FineWeb](https://arxiv.org/abs/2406.17557). It has a 10B token version, which is
around the right size that we'll need, and its authors claim that their
filtering produces models that work well.

The exact blend of text data, data from other sources and filtering has a big
impact on performance which means that it is a closely guarded secret by the
big AI companies. The only way I can think of to build a dataset that produces
great models is to train several models with different blends of data and
investigate the properties of the resulting models. Because this is an
extremely expensive process, the only people that are able to do these
experiments are the big AI labs and they understandably keep the results secret.

Because nobody has let me borrow a datacenter to perform these experiments,
I'm keeping things simple with a purely web-data dataset.

## Tokenising
At time of writing, nobody has figured out how to pass text data directly to a
language model in a way that results in a working model so we instead need to
convert our text data into numbers. This is done through a process called
tokenising.

As explained above, our GPT accepts an array of integers as an input. Each of
these integers is called a token and represents a string of data. For example,
in the tokeniser I used for GPT-2, the phrase "artificial intelligence" gets
converted into `[433, 9542, 4430]`:

![Screenshot 2024-07-11 at 12 57 52](https://github.com/bclarkson-code/Tricycle/assets/57139598/3503d3e8-7b26-44b1-8e68-286ad1bef139)

Our tokeniser needs to have a few properties:
 - It should be able to convert any string into tokens (including unicode
characters so we can support non-english languages).
 - Common substrings should be given their own tokens (otherwise our model has
to spend a while learning which letters go after each other rather than
learning higher level features of language)

There is an elegant algorithm that meets these requirements that tricycle uses
for tokenising called byte pair encoding.

First of all, the text is converted into an array of bytes and each individual
byte is replaced with a token. This gives us 256 unique tokens (one for each
byte). Then, we start the training loop.

We search through our array and find the most common pair of tokens. We give
this pair a new token and then replace every ocurrence of this pair with the
new token. Then we repeat until we have the desired number of tokens.

Then, if we want to convert some new text into tokens, we can convert it into
bytes and look through our list of unique tokens to see if we can replace
any pairs with tokens. We continue this process until we can no longer replace
pairs with tokens in our list.

The full details of this algorithm can be found in the [BPETokeniser](https://github.com/bclarkson-code/Tricycle/blob/main/src/tricycle/tokeniser.py#L55). At time of writing, the tokeniser is too slow for practical use on large
datasets but development is ongoing. In the mean time, `train_smol_gpt.py` uses
OpenAI's tiktoken tokeniser.

## Getting data into the model
Now we have an array of tokens, all that remains is to feed them into the
model. When we're training the model, we want to feed in some tokens and ask
the model to predict the next token. In practice, we select a fixed number
of tokens (the context window) and feed this into the model. Then we shift
that context window along by one token in the dataset and use this as a label.

![Screenshot 2024-07-11 at 14 17 30](https://github.com/bclarkson-code/Tricycle/assets/57139598/773798a4-b2ee-4513-b07c-2856929ea3eb)

Now, every time we want to get some data to put into the model, we can choose
an index in our array of tokens and generate our input and label from that.
Finally, as mentioned above, performing batched operations is much faster than
single operations so we'll gather a number of input-label pairs and combine
them into two arrays, one for inputs and one for outputs. Then we can pass our
inputs into the model, calculate the loss with the labels, backpropagate and
update our weights (more on this in a bit).

With this, we have everything we need to [train a language model](https://github.com/bclarkson-code/Tricycle/wiki/training-a-language-model)