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

# Word Embedding – Complete Mathematical Formulas

## 1. Embedding Matrix Initialization

\[
E \in \mathbb{R}^{V \times D}
\]

\[
E_{ij} \sim \mathcal{N}(0,\sigma^2)
\]

## 2. Output Weight Matrix

\[
W \in \mathbb{R}^{D \times V}
\]

## 3. Bias Vector

\[
b \in \mathbb{R}^{V}
\]

## 4. Embedding Lookup

\[
\boxed{X=E[cur\_id]}
\]

## 5. Linear Transformation

\[
\boxed{Z=XW+b}
\]

## 6. Individual Logit Calculation

\[
\boxed{Z_j=\sum_{k=1}^{D}X_kW_{kj}+b_j}
\]

## 7. Softmax

\[
\boxed{P_j=\frac{e^{Z_j}}{\sum_{i=1}^{V}e^{Z_i}}}
\]

Numerically stable Softmax:

\[
\boxed{P_j=\frac{e^{Z_j-m}}{\sum_{i=1}^{V}e^{Z_i-m}}}
\]

\[
m=\max(Z)
\]

## 8. One-Hot Target

\[
Y_j=
\begin{cases}
1 & j=next\_id\\
0 & j\neq next\_id
\end{cases}
\]

## 9. Cross-Entropy Loss

\[
\boxed{L=-\log(P_{correct})}
\]

\[
L=-\sum_{j=1}^{V}Y_j\log(P_j)
\]

## 10. Average Loss

\[
\boxed{L_{avg}=\frac{1}{N}\sum_{i=1}^{N}L_i}
\]

## 11. Gradient of Loss with Respect to Logits

\[
\boxed{\frac{\partial L}{\partial Z}=P-Y}
\]

## 12. Gradient of Output Weights

\[
\boxed{\frac{\partial L}{\partial W}=X^T(P-Y)}
\]

\[
\boxed{\frac{\partial L}{\partial W_{kj}}=X_k(P_j-Y_j)}
\]

## 13. Gradient of Bias

\[
\boxed{\frac{\partial L}{\partial b}=P-Y}
\]

## 14. Gradient of Embedding Vector

\[
\boxed{\frac{\partial L}{\partial X}=W(P-Y)}
\]

\[
\boxed{
\frac{\partial L}{\partial X_k}
=
\sum_{j=1}^{V}W_{kj}(P_j-Y_j)
}
\]

## 15. Gradient Descent – Weight Update

\[
\boxed{W_{new}=W_{old}-\eta\frac{\partial L}{\partial W}}
\]

## 16. Gradient Descent – Bias Update

\[
\boxed{b_{new}=b_{old}-\eta\frac{\partial L}{\partial b}}
\]

## 17. Gradient Descent – Embedding Update

\[
\boxed{
E_{new}[cur\_id]
=
E_{old}[cur\_id]
-
\eta\frac{\partial L}{\partial X}
}
\]

## 18. Cosine Similarity

\[
\boxed{Cosine(A,B)=\frac{A\cdot B}{\|A\|\|B\|}}
\]

Expanded:

\[
\boxed{
Cosine(A,B)=
\frac{\sum_{i=1}^{D}A_iB_i}
{
\sqrt{\sum_{i=1}^{D}A_i^2}
\sqrt{\sum_{i=1}^{D}B_i^2}
}
}
\]

---

## Important Dimensions

\[
E: V\times D
\]

\[
X: 1\times D
\]

\[
W: D\times V
\]

\[
b: 1\times V
\]

\[
Z: 1\times V
\]

\[
P: 1\times V
\]

\[
dW: D\times V
\]

\[
db: 1\times V
\]

\[
dX: 1\times D
\]
