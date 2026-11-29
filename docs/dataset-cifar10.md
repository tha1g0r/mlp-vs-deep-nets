# CIFAR-10

## Características principais

- **60.000 imagens coloridas (RGB)** de 32×32 pixels.
- **10 classes:** avião, automóvel, pássaro, gato, cervo, cachorro, sapo, cavalo, navio e caminhão.
- **6.000 imagens por classe**, ou seja, a base é perfeitamente balanceada.
- **Divisão padrão:** 50.000 imagens para treino e 10.000 para teste (1.000 por classe no teste).
- Cada imagem tem formato 32×32×3 (3.072 valores por imagem).

## Dimensões

$X$ tem shape `(m, 32, 32, 3)`:

- **m:** número de amostras (imagens).
- **32:** altura em pixels.
- **32:** largura em pixels.
- **3:** canais de cor (R, G, B).

Cada valor é um inteiro de 0 a 255 (intensidade do pixel naquele canal). Então `X[0]` é uma imagem de shape `(32, 32, 3)`, e `X[0, 10, 5, 1]` é o valor do canal verde no pixel da linha 10, coluna 5.

$y$ tem shape `(m, 1)`: uma coluna, com o **rótulo inteiro da classe** (0 a 9) de cada imagem. É uma matriz coluna, não um vetor.

| Rótulo | Classe |
| --- | --- |
| 0 | avião |
| 1 | automóvel |
| 2 | pássaro |
| 3 | gato |
| 4 | cervo |
| 5 | cachorro |
| 6 | sapo |
| 7 | cavalo |
| 8 | navio |
| 9 | caminhão |

O mapeamento também está disponível como `CIFAR10_CLASSES` em `src.data`, para reutilização nos notebooks.
