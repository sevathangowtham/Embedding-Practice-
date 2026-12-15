this has contain embedding in simple math and without any libray pure python code.

small glance about word embedding.
 so comput can not understand the word or text like human do . computer so good at with numbers this ios the hole idea of embedding.

 # proper explanation.
 computer does not aturaly understand meaning of the word like human do. word embedding is one way to reprecent the meaning and relation of the word.

 which mean the embedding will carry the mening and relationship list of number or a vector. 

 ## what exactly embedding.

 word embedding is process of reprcending list of number or a vector where the number learn from leanguage or test data to capture useful relationship and patter between the wword. 


# what job word embedding exactly do:
```
inpute sentence 
      Tokenizer : convert text into token id 
      embedding : convert the each token id into vector number
      Transformer -> Attention . Feed Foward -> process the vector
      output layer : predict the score for next token
```
 for my understanding keep in a mind : embedding does not understadn complete sentence itself. it provide initial learned reprerention.

## Output :
```
['a', 'at', 'car', 'cat', 'dog', 'drove', 'mat', 'on', 'ran', 'road', 'rug', 'sat', 'stopped', 'the', 'to']
{'a': 0, 'at': 1, 'car': 2, 'cat': 3, 'dog': 4, 'drove': 5, 'mat': 6, 'on': 7, 'ran': 8, 'road': 9, 'rug': 10, 'sat': 11, 'stopped': 12, 'the': 13, 'to': 14}
[(13, 3), (3, 11), (11, 7), (7, 13), (13, 6), (13, 4), (4, 11), (11, 7), (7, 13), (13, 10), (13, 3), (3, 8), (8, 14), (14, 13), (13, 4), (13, 4), (4, 8), (8, 14), (14, 13), (13, 3), (0, 2), (2, 5), (5, 7), (7, 13), (13, 9), (13, 2), (2, 12), (12, 1), (1, 13), (13, 9)]
vocab_size V = 15, pairs = 30, D = 8
starting loss = 2.703  (guessing = ln(V) = 2.708)
BEFORE: sim(cat,dog) = -0.046, sim(cat,car) = -0.620

epoch   1   loss = 2.483
epoch  10   loss = 0.895
epoch  50   loss = 0.785
epoch 100   loss = 0.773
epoch 200   loss = 0.762
epoch 400   loss = 0.760

AFTER : sim(cat,dog) = 1.000, sim(cat,car) = -0.027
closest to 'cat': ['dog', 'mat', 'road']

SUCCESS CHECKS
  loss below ln(V)     : PASS
  cat closer to dog    : PASS
```