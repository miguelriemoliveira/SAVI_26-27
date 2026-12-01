Cenas do dia da apresentação - Trabalho 1
==============
Miguel Riem Oliveira <mriem@ua.pt>
2026-2027

Cinco cenas novas, geradas pelo simulador, sem `ground_truth.json` nem `config.json`. Cada cena tem apenas as imagens a cores (`rgb`), as nuvens de pontos (`point_clouds`) e os parâmetros intrínsecos da câmara (`intrinsics.json`), no formato descrito no enunciado.

Cada cena muda alguma coisa em relação às cenas de exemplo do enunciado. O objetivo é perceber até que ponto o vosso programa é geral: se funciona em casos que não viu, ou se depende de valores ajustados às cenas com que foi desenvolvido. A ordem das cenas segue a do programa: primeiro o registo, depois o pré-processamento e a segmentação, e por fim o ajuste das caixas, do caso mais fácil para o mais difícil.

| Cena | Número de caixas | O que se avalia |
|---|---|---|
| `cena_1` | 3 | Registo |
| `cena_2` | 3 | Pré-processamento e segmentação |
| `cena_3` | 3 | Ajuste das caixas, caso fácil |
| `cena_4` | 3 | Ajuste das caixas, caso difícil (Nível 3) |
| `cena_5` | 4 | Ajuste das caixas, caso muito difícil (Nível 4) |

Por exemplo:

```
./main.py --scene <caminho>/Trabalho1/cenas_dia_apresentacao/cena_1 --num_boxes 3
```

Em cada cena mostram-se a seguir quatro das imagens, com o seu número.

## cena_1: registo

![Image](docs/cena_1.jpg)

Três caixas separadas, sobre a mesa. As câmaras não estão num anel em redor da mesa: seguem uma trajetória irregular, como uma câmara levada à mão, a alturas e a distâncias diferentes, com intervalos diferentes entre imagens consecutivas, e sem dar a volta completa à mesa.

**O que se avalia:** o registo (Parte 1) sem pressupor que as câmaras estão num anel, à mesma altura e igualmente espaçadas. Como a mesa não é vista de todos os lados, há também faces das caixas que nenhuma câmara vê. O que fazem a _bounding box_ e o ajuste por otimização nessas direções?

## cena_2: pré-processamento e segmentação

![Image](docs/cena_2.jpg)

Três caixas separadas, uma delas pequena e perto da borda da mesa. A mesa não é a das cenas de exemplo: tem outras dimensões, outra altura e não está perfeitamente horizontal.

**O que se avalia:** o pré-processamento e a segmentação (Parte 2). A mesa deve ser detetada sem pressupor a direção da sua normal, a sua altura ou as suas dimensões, e os seus limites devem ser estimados a partir dos dados. A caixa pequena junto à borda não pode ser cortada com a mesa nem descartada como ruído.

## cena_3: ajuste das caixas, caso fácil

![Image](docs/cena_3.jpg)

Três caixas separadas, da mesma cor. A cor e as dimensões das caixas são diferentes das das cenas de exemplo (há um cubo pequeno e uma caixa comprida e baixa), e o número de imagens também.

**O que se avalia:** o ajuste das caixas (Parte 3) num caso simples, com caixas separadas. Um programa geral não depende da cor das caixas, de uma gama de dimensões nem do número de imagens.

## cena_4: ajuste das caixas, caso difícil (Nível 3)

![Image](docs/cena_4.jpg)

Três caixas da mesma cor, em contacto, que formam um único _cluster_: duas caixas lado a lado, com alturas diferentes, e uma terceira empilhada sobre a mais alta e rodada em relação a ela.

**O que se avalia:** a separação e o ajuste de caixas em contacto usando apenas a geometria (Nível 3), incluindo uma caixa empilhada.

## cena_5: ajuste das caixas, caso muito difícil (Nível 4)

![Image](docs/cena_5.jpg)

Quatro caixas de cores diferentes, em contacto. Duas delas têm a mesma altura e estão encostadas, pelo que só a cor as distingue. Há uma caixa muito baixa e uma caixa empilhada e rodada.

**O que se avalia:** o uso da cor na segmentação, no ajuste, ou em ambos (Nível 4). A caixa baixa testa também os limiares usados para retirar a mesa: com limiares largos, desaparece com ela.

## Organização da sessão

A partir do momento em que estas cenas são publicadas, cada grupo tem meia hora para testar o seu programa com elas.

Seguem-se as apresentações dos grupos. Na apresentação, podem mostrar os resultados nas vossas próprias cenas ou nestas cenas, mas estas valem mais. São vocês que escolhem quais das cinco cenas mostram: quantas mais conseguirem mostrar, melhor, e mostrar as cinco terá, naturalmente, uma valorização muito boa.

**Atenção:** preparem o vosso código para correr e guardar os resultados, de forma a que, ao fim da meia hora, possam mostrar os resultados sem ter de voltar a correr tudo. Isto é especialmente importante se o vosso programa demorar muito tempo a correr.

Não façam commit nem push dos ficheiros das cenas para o repositório do vosso grupo, porque são muito grandes (cerca de 200 MB). Incluam apenas os resultados.

No fim da meia hora, todos os grupos fazem commit e push do código e dos resultados para o repositório do grupo. O que for enviado depois disso não conta para a apresentação.

Quando chegar a vez do vosso grupo, vamos ver juntos, na página do vosso repositório no GitHub, a lista de commits e escolher o último feito antes do fim da meia hora. Ao lado de cada commit está o seu identificador, um código curto como `a1b2c3d`. Depois, no vosso portátil, dentro da pasta do repositório, correm:

```
git stash -u
git fetch
git checkout a1b2c3d
```

O `git stash -u` guarda o que tiverem por gravar, para não perderem nada, e o `git checkout` põe a pasta exatamente como estava nesse commit. O git vai avisar que está em "detached HEAD", o que é normal. A apresentação é feita a partir daí.

No fim da apresentação, para voltarem ao estado anterior, correm:

```
git checkout main
git stash pop
```

Se o ramo principal do vosso repositório não se chamar `main` (pode chamar-se `master`), usem esse nome.
