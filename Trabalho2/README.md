Trabalho prático 2 - SAVI
==============
Miguel Riem Oliveira <mriem@ua.pt>
2026-2027

# Trabalho Prático: O que está na caixa?

**Reconhecimento do conteúdo de caixas sobre uma mesa, com geometria e redes neuronais**

## Informações gerais

- O trabalho é feito por grupos de um ou dois alunos, à escolha dos alunos. **Não se podem repetir os grupos do trabalho 1**: dois alunos que fizeram juntos o trabalho 1 não podem fazer juntos o trabalho 2;
- Este trabalho **não depende do código do trabalho 1**: as poses e as dimensões das caixas são fornecidas em todas as cenas. Ainda assim, se conseguir integrar o que fez no trabalho 1, é uma boa ideia fazê-lo: o sistema passa a estimar as poses e a reconhecer o conteúdo, de início a fim (ver "Extras");
- Cada grupo cria um repositório no GitHub chamado `savi-2026-2027-trabalho2-grupoX`, em que X é o número do grupo. Se o repositório for privado, convide o professor (`miguelriemoliveira`) como colaborador;
- A entrega e a apresentação são no dia marcado para o exame da época normal ou, em alternativa, no dia marcado para o exame da época de recurso. **O trabalho só pode ser apresentado numa das duas épocas**: não é possível apresentá-lo na época normal e voltar a apresentá-lo na de recurso para melhorar a nota;
- O trabalho vale 50% da nota da avaliação discreta;
- O que o repositório deve conter no final está descrito em "Entrega".

## Introdução

No [trabalho 1](https://github.com/miguelriemoliveira/SAVI_26-27/tree/main/Trabalho1) o seu sistema aprendeu a dizer **onde** está cada caixa e que dimensões tem. Agora vai dizer **o que está** lá dentro.

Cada caixa tem agora fotografias impressas nas faces, que mostram o tipo de produto que contém: sapatos, cadeiras, candeeiros, e assim por diante. O objetivo é que o sistema receba uma cena nova e responda, para cada caixa: "está aqui, mede isto e contém sapatos", ou então "não sei o que contém".

Os dois trabalhos completam-se:

- A **geometria** (trabalho 1) diz onde está cada face de cada caixa. Com isso, é possível recortar cada face das imagens e vê-la de frente, como se a câmara estivesse à sua frente;
- A **aprendizagem** (trabalho 2) olha para esse recorte e diz que produto lá está.

```mermaid
flowchart LR
    A[Cena: imagens e nuvens de pontos] --> C[Recorte das faces]
    B[Poses e dimensões fornecidas: poses.json]
    B --> C
    C --> D[Classificador]
    E[Fotografias de produtos] --> F[Treino]
    F --> D
    D --> G[Fusão de faces e câmaras]
    G --> H[Conteúdo de cada caixa]
```

Repare que não é preciso treinar uma rede para **detetar** as caixas nas imagens, porque a geometria já o faz. A rede só tem de **classificar**.

O ponto central do trabalho é outro: **uma rede treinada com fotografias limpas pode falhar quando recebe recortes de uma câmara real ou simulada.** Os recortes são pequenos, desfocados, têm ruído e sombras, e podem estar parcialmente tapados. Medir esta diferença, perceber de onde vem e reduzi-la é a parte mais importante do que se pede.

## O que é fornecido

### Dataset `savi_products`

Fotografias de produtos, retiradas do dataset [Amazon Berkeley Objects](https://amazon-berkeley-objects.s3.amazonaws.com/index.html) (licença CC BY 4.0, que obriga a referir a origem no seu `README.md`). Há 10 categorias, com 99 a 150 fotografias cada:

| _Label_ | Categoria | | _Label_ | Categoria |
|---|---|---|---|---|
| `shoes` | sapatos | | `lamp` | candeeiros |
| `chair` | cadeiras | | `hat` | chapéus |
| `sofa` | sofás | | `suitcase` | malas de viagem |
| `handbag` | malas de mão | | `drinking_cup` | copos e canecas |
| `backpack` | mochilas | | `light_bulb` | lâmpadas |

Algumas categorias são parecidas de propósito, como cadeiras e sofás, ou malas de mão e mochilas.

```
savi_products/
    photos/
        shoes/0185f0bc.jpg
        ...
        light_bulb/f2c9907d.jpg
        unknown/          # produtos que não pertencem a nenhuma das 10 categorias
    photos.csv            # ficheiro, label, número do produto, identificador original
    credits.txt           # origem e licença
```

A pasta está em `Trabalho2/savi_products`, no repositório da disciplina. O simulador encontra-a sozinho.

Atenção à diferença entre **categoria** e **produto**. A categoria é, por exemplo, `suitcase`. O produto é um artigo concreto, por exemplo um certo modelo de mala. O mesmo artigo pode aparecer em várias fotografias, por exemplo em duas cores, e todas têm o mesmo número na coluna `product` (ver Parte 1).

### Simulador

O SAVI Box Simulator tem uma versão nova, em que as caixas podem ter fotografias nas faces. Tudo o resto funciona como no trabalho 1. As regras são estas:

- Cada caixa pertence a **uma** categoria;
- As quatro faces laterais e o topo têm, cada uma, uma fotografia **diferente** da mesma categoria. A base não se vê;
- A fotografia ocupa o maior quadrado que cabe na face, centrado e sem distorção. O resto da face tem a cor da caixa;
- Nas faces laterais, o lado de cima da fotografia está virado para cima. No topo, a fotografia pode estar em qualquer uma de quatro orientações (0°, 90°, 180° ou 270°).

O código está na pasta [`simulator`](simulator). Para o abrir:

```
cd Trabalho2/simulator
pip install -r requirements.txt
./savi_box_simulator.py
```

Se o dataset estiver noutra pasta, indique-a com `--photos <pasta>`.

**Na interface gráfica,** cada caixa tem agora um campo **content**, onde se escolhe a categoria. O botão **New photos** sorteia outras fotografias da mesma categoria.

**Sem interface,** além do `--batch` do trabalho 1, há a opção `--random`, que sorteia cenas completas (caixas, posições, dimensões, conteúdos e fotografias) de um dos níveis deste trabalho:

```
./savi_box_simulator.py --batch configs/level_*.json
./savi_box_simulator.py --random 30 --level 2
./savi_box_simulator.py --random 30 --level 2 --photo_list test.txt --seed 1000 --output scenes/test
```

| Opção | Efeito |
|---|---|
| `--random N` | Gera N cenas aleatórias |
| `--level` | Nível das cenas, de 1 a 4 (ver "Níveis de dificuldade") |
| `--seed` | Número da primeira cena. O mesmo número dá sempre a mesma cena |
| `--photo_list` | Ficheiro de texto com as fotografias que podem ser usadas, uma por linha, escritas como na coluna `file` do `photos.csv`. Serve para separar as fotografias de treino das de teste |
| `--output` | Pasta onde as cenas são escritas |
| `--no_noise` | Gera as imagens sem ruído |

Cada cena ocupa cerca de 40 MB, quase tudo nuvens de pontos. Uma centena de cenas são 4 GB: depois de tirar os recortes, pode apagá-las.

O formato das cenas é o do trabalho 1, com dois acrescentos:

```
scene/
    point_clouds/000.ply
    rgb/000.png
    ...
    intrinsics.json
    poses.json             # NOVO: poses das câmaras, poses e dimensões das caixas
    ground_truth.json      # agora com o campo "content" de cada caixa; não existe nas cenas de teste
    config.json            # não existe nas cenas de teste
```

**O ficheiro `poses.json`** tem o formato do `result.json` do trabalho 1 e contém os valores corretos. Existe em todas as cenas, incluindo as do dia da apresentação, e **deve ser usado**. Assim, todos os grupos partem do mesmo ponto, qualquer que tenha sido o resultado de cada aluno no trabalho 1.

Tal como no trabalho 1, o `ground_truth.json` e o `config.json` só podem ser usados para calcular erros e para atribuir _labels_ aos recortes de treino, nunca para dar uma resposta.

## O programa a desenvolver

O programa principal recebe a pasta da cena e o modelo treinado, e escreve um ficheiro `result.json`:

```
./main.py --scene scene_folder --model model.pt --poses scene_folder/poses.json
```

Com `--poses` indica-se o ficheiro de poses a usar: o `poses.json` fornecido ou, na Parte 6, uma versão sua com erros acrescentados.

O resultado tem o formato do trabalho 1, com mais três campos por caixa:

```json
{
  "cameras": [ ... ],
  "boxes": [
    {
      "T_camera0_box": [ ... ],
      "length": 0.30,
      "width": 0.20,
      "height": 0.15,
      "content": "shoes",
      "confidence": 0.93,
      "views_used": 7
    },
    {
      "T_camera0_box": [ ... ],
      "length": 0.22,
      "width": 0.18,
      "height": 0.14,
      "content": "unknown",
      "confidence": 0.31,
      "views_used": 4
    }
  ]
}
```

- `content`: um dos 10 _labels_, ou `unknown`;
- `confidence`: probabilidade da categoria mais provável, depois da fusão (Parte 5), entre 0 e 1;
- `views_used`: número de recortes usados na decisão.

O treino é feito por um programa à parte, `train.py`, que grava o modelo.

## Parte 1: Dados

1. Escreva a classe `Dataset` que lê as fotografias e os _labels_ (Parte 09);
2. Mostre um mosaico com exemplos de cada categoria e a distribuição do número de fotografias por categoria;
3. Divida os dados em treino, validação e teste. **Todas as categorias têm de estar nos três conjuntos**: para reconhecer malas, a rede tem de ver malas no treino. Mas as fotografias de um mesmo artigo ficam todas no mesmo conjunto. Por exemplo, se um modelo de mala tem uma fotografia em azul e outra em vermelho, as duas vão para o treino, ou as duas para o teste. Caso contrário, a rede pode acertar no teste por já ter visto aquele artigo, e não por saber o que é uma mala. Para isso, faça a divisão pelo número na coluna `product`, dentro de cada categoria;
4. Grave a divisão num ficheiro, para que todas as experiências usem exatamente os mesmos conjuntos.

Os três conjuntos têm papéis diferentes. O de treino ajusta os pesos da rede. O de validação serve para escolher entre alternativas (arquitetura, _learning rate_, número de épocas, limiares). O de teste só se usa no fim, para dar o resultado que vai para o relatório.

**A analisar:**

- O que acontece à _accuracy_ de teste se dividir ao acaso por fotografia, sem olhar para a coluna `product`? Esse valor é de confiança?
- Porque não se deve escolher o melhor modelo com o conjunto de teste?

## Parte 2: Classificador

Treine e compare **dois classificadores**, com imagens de entrada pequenas (por exemplo, 64x64 ou 128x128):

1. **Rede própria:** uma CNN pequena, definida e treinada por si desde o início (Parte 09). Justifique as camadas que escolheu;
2. **Rede pré-treinada:** uma rede do `torchvision` treinada no ImageNet (por exemplo, a ResNet-18), em que substitui a última camada por uma com 10 saídas e volta a treinar, só essa camada ou a rede toda.

Para cada uma, apresente:

- As curvas da _loss_ de treino e de validação ao longo das épocas, e o ponto em que começa o _overfitting_;
- A _accuracy_, e a _precision_, o _recall_ e o _F1-score_ por categoria e em média (Parte 09);
- A matriz de confusão;
- O número de parâmetros e o tempo de treino;
- Um mosaico com fotografias mal classificadas, com o _label_ certo e o previsto.

**A analisar:**

- Quanto ganha a rede pré-treinada? Porque é que o ganho é maior quando há poucas fotografias?
- Que categorias se confundem mais? Faz sentido, olhando para as fotografias?

## Parte 3: Recorte das faces

Esta parte liga a geometria à aprendizagem. Para cada caixa, cada face e cada câmara, obtenha um recorte quadrado da fotografia, vista de frente.

1. **Cantos:** calcule, no referencial da caixa, os quatro cantos do quadrado onde está a fotografia, em cada face;
2. **Projeção:** passe os cantos para o referencial da câmara e projete-os na imagem com os parâmetros intrínsecos:

   $$p_{camera} = (T_{camera0,camera})^{-1} \; T_{camera0,box} \; p_{box}$$

3. **Retificação:** com os quatro cantos na imagem e os quatro cantos do recorte, calcule a homografia e aplique-a (`cv2.getPerspectiveTransform` e `cv2.warpPerspective`);
4. **Visibilidade:** decida se o recorte serve. Um recorte só é útil se:
   - a face está virada para a câmara, e não demasiado de lado;
   - os quatro cantos estão dentro da imagem;
   - a face ocupa píxeis suficientes;
   - **nenhuma outra caixa está à frente.** Compare a profundidade a que a face devia estar com a profundidade medida pela câmara, dada pela nuvem de pontos dessa imagem.

**Comparação com o _ground truth_:** gere uma cena sem ruído e mostre, lado a lado, cada recorte e a fotografia original. Apresente também, para uma cena com várias caixas em contacto, um mosaico com todos os recortes, aceites e rejeitados, e o motivo da rejeição.

**A analisar:**

- Quantos píxeis tem uma face na imagem original? Faz sentido retificar para 224x224 uma face que só ocupa 50x50 píxeis?
- O que acontece ao recorte se trocar a ordem dos cantos? Como garante que a fotografia não fica em espelho ou rodada?
- A pose da caixa tem simetrias (trabalho 1): a mesma caixa pode vir rodada 90° ou 180°, com o comprimento e a largura trocados. Que efeito tem isso nos recortes das faces laterais? E no do topo?

## Parte 4: Das fotografias para a cena

Esta é a parte central do trabalho. Crie no simulador um conjunto de cenas variadas, obtenha os recortes com a Parte 3 e atribua-lhes os _labels_ com o `ground_truth.json`. **É o grupo que cria este dataset.**

**Atenção:** reserve cenas só para teste. As fotografias usadas nestas cenas têm de pertencer ao conjunto de teste da Parte 1 (use a opção `--photo_list` do simulador). Se a rede já viu a fotografia no treino, o resultado não vale nada.

Avalie os mesmos recortes de teste com estes modelos:

| Modelo | Treinado com | _Accuracy_ em fotografias | _Accuracy_ em recortes |
|---|---|---|---|
| A | Fotografias limpas | | |
| B | Fotografias com _data augmentation_ | | |
| C | Fotografias com _data augmentation_ e recortes do simulador | | |

1. **Modelo A:** o da Parte 2, sem alterações. Meça a diferença entre as duas colunas;
2. **Modelo B:** escolha transformações que imitem o que acontece a um recorte (redução de resolução, desfoque, ruído, brilho, pequenos erros nos cantos, oclusão parcial). **Olhe primeiro para os recortes e escolha depois as transformações**, em vez de usar uma lista feita;
3. **Modelo C:** junte ao treino recortes tirados de cenas geradas com fotografias do conjunto de treino.

Preencha a tabela para a rede própria e para a rede pré-treinada.

**A analisar:**

- Qual das transformações mais contribuiu? Para saber, retire uma de cada vez e compare;
- O modelo B perdeu _accuracy_ nas fotografias limpas? Porquê?
- Que _accuracy_ teria um modelo que respondesse sempre ao acaso? Compare com a do modelo A nos recortes;
- Como varia a _accuracy_ com o número de píxeis da face na imagem original? E com o ângulo entre a face e a câmara?

## Parte 5: Uma resposta por caixa

Cada caixa é vista por várias câmaras e tem várias faces visíveis. Em vez de uma resposta por recorte, pretende-se uma resposta por caixa.

1. **Fusão:** combine as previsões de todos os recortes de uma caixa. Compare pelo menos duas formas: voto da maioria e média das probabilidades. Pode depois dar mais peso aos melhores recortes (maiores, mais de frente, menos tapados);
2. **Desconhecidos:** algumas caixas têm produtos que não pertencem a nenhuma das 10 categorias. A rede vai sempre escolher uma das 10, muitas vezes com confiança elevada. Encontre uma forma de responder `unknown`. O ponto de partida é um limiar na probabilidade máxima. Outra hipótese é treinar com uma categoria adicional, usando as fotografias da pasta `unknown`.

Apresente a _accuracy_ por recorte e por caixa, e um gráfico que mostre, ao variar o limiar, a fração de desconhecidos corretamente rejeitados e a fração de caixas conhecidas rejeitadas por engano. Escolha o limiar com as cenas de validação.

As caixas desconhecidas do dia da apresentação têm produtos de categorias que **não** estão na pasta `unknown`.

**A analisar:**

- Quatro recortes da mesma face, vistos por quatro câmaras, valem tanto como quatro recortes de faces diferentes? Porquê?
- A que corresponde uma confiança de 0,9? Das respostas com essa confiança, quantas estão certas?
- O que é pior numa aplicação industrial: dizer `unknown` a mais, ou dar uma resposta errada? O seu limiar reflete essa escolha?

## Parte 6: Sensibilidade aos erros de pose

Até aqui usou poses corretas. Num sistema real, as poses são estimadas e têm erros. Esta parte mede quanto erro o reconhecimento aguenta.

1. Parta do `poses.json` e acrescente-lhe erros cada vez maiores, na posição (por exemplo, de 0 a 30 mm), na rotação (por exemplo, de 0 a 10°) e nas dimensões;
2. Desenhe o gráfico da _accuracy_ por caixa em função de cada tipo de erro;
3. Marque nesses gráficos os erros típicos que cada elemento do grupo obteve no seu trabalho 1. Bastam os valores do relatório, não é preciso correr o código.

**A analisar:** que precisão geométrica é realmente necessária para reconhecer o conteúdo? Foi preciso chegar ao milímetro? E para que outra aplicação seria?

## Níveis de dificuldade

Para cada nível, crie várias cenas e apresente a _accuracy_ por caixa. Nestas cenas use caixas com todas as dimensões acima de 10 cm, para que as fotografias tenham píxeis suficientes.

| Nível | Cena |
|---|---|
| 1 | 2 a 4 caixas separadas, só com categorias conhecidas |
| 2 | 3 a 5 caixas em contacto ou empilhadas, com faces parcialmente tapadas |
| 3 | Nível 2, com a opção **Exposure changes** ligada |
| 4 | Nível 3, com caixas de conteúdo desconhecido |

## Extras

- **Sistema completo:** troque o `poses.json` pelo resultado do trabalho 1 de um dos elementos do grupo, ou junte o melhor dos dois, e compare a _accuracy_ com a que obteve com as poses fornecidas;
- **Dados reais:** imprima fotografias, cole-as em caixas, adquira uma cena com uma câmara RGB-D e corra o sistema. Que modelo da Parte 4 funciona melhor?
- **Detetor de objetos:** treine uma rede que encontre e classifique as fotografias diretamente na imagem, sem usar a geometria. Compare com o seu sistema: precisão, tempo e quantidade de dados de treino;
- **Classificar sem treinar:** use um modelo que relaciona imagens com texto, como o CLIP, e compare com os seus classificadores;
- **Onde olha a rede:** mostre que zonas do recorte mais pesaram na decisão, por exemplo com Grad-CAM. A rede olha para o produto ou para o fundo?
- **Próxima melhor vista:** quando a confiança é baixa, calcule de onde devia a câmara olhar a seguir.

## Uso de inteligência artificial

O uso de IA é recomendado, tal como no trabalho 1. Pode usar qualquer ferramenta, gratuita ou paga; a ferramenta escolhida não conta para a nota. Conta a forma como trabalha com ela. Cinco hábitos que fazem diferença:

1. **Dar contexto:** mantenha no repositório um ficheiro com o que a IA precisa de saber (objetivo, formatos, referenciais, convenções, como correr e testar);
2. **Planear primeiro:** peça e discuta um plano antes de pedir código;
3. **Dar uma forma de verificar:** por exemplo, um teste que projeta os cantos de uma face e os compara com valores conhecidos. Uma IA que pode correr um teste corrige-se a si própria;
4. **Avançar em passos pequenos,** com um _commit_ em cada passo que funciona;
5. **Perceber antes de aceitar:** se não consegue explicar uma linha, peça que lha explique, ou não a use.

Entregue um ficheiro `uso_de_ia.md`, com uma página no máximo, que responda a três perguntas:

- Que partes fez com IA, e como verificou que estavam certas?
- Descreva um caso concreto em que a IA errou. Como deu por isso e o que fez?
- Que decisão importante foi sua, e não da IA?

## Dia da apresentação

1. No início da sessão, todos os grupos recebem cenas novas, com fotografias que nunca foram distribuídas. As cenas trazem o `poses.json`, mas não o `ground_truth.json` nem o `config.json`;
2. Cada grupo tem 30 minutos para correr o programa nessas cenas e enviar para o repositório o código e os ficheiros `result.json`. Não envie os ficheiros das cenas, porque são muito grandes;
3. Conta o último _commit_ feito antes do fim dos 30 minutos. A apresentação é feita a partir dele;
4. O desempenho é a fração de caixas com o `content` certo, incluindo as desconhecidas. Uma caixa em falta conta como errada;
5. Segue-se a defesa oral, com perguntas a cada elemento do grupo e uma pequena alteração ao código feita no momento.

**Não se treina nada neste dia.** Traga o modelo já treinado e confirme antes que o programa corre de início a fim num computador do grupo.

## Avaliação

| Componente | Peso |
|---|---|
| Parte 1: dados | 5% |
| Parte 2: classificador | 15% |
| Parte 3: recorte das faces | 10% |
| Parte 4: das fotografias para a cena | 10% |
| Parte 5: uma resposta por caixa | 10% |
| Parte 6: sensibilidade aos erros de pose | 5% |
| Desempenho nas cenas do dia da apresentação | 10% |
| Defesa oral | 15% |
| Repositório GitHub: código e README | 5% |
| Uso de IA: `uso_de_ia.md` | 5% |
| Extras | 10% |

Os níveis de dificuldade contam dentro das Partes 4 e 5.

## Entrega

O repositório do grupo deve conter, no fim:

- O código Python, claro e comentado: `main.py`, `train.py` e os módulos que usam;
- O modelo treinado que é usado no dia da apresentação. O GitHub não aceita ficheiros com mais de 100 MB: se o modelo for maior, ponha no `README.md` uma ligação para o descarregar;
- O ficheiro com a divisão dos dados (Parte 1) e os ficheiros de configuração das cenas;
- O ficheiro `uso_de_ia.md`;
- Um `README.md` com a abordagem de cada parte, os resultados com tabelas, gráficos e imagens, a resposta às questões colocadas e as dificuldades encontradas.

Não inclua o dataset nem as cenas.

## Por onde começar

As Partes 2 e 3 são independentes, por isso num grupo de dois podem avançar em paralelo. Uma ordem possível:

1. Parte 1 e rede própria da Parte 2, a funcionar de início a fim, mesmo que com maus resultados;
2. Parte 3, com uma única caixa, uma câmara e sem ruído;
3. Juntar as duas num `main.py` que já escreve o `result.json`. **A partir daqui tem um sistema completo para melhorar;**
4. Partes 4 e 5, onde está a maior parte do ganho;
5. Parte 6 e extras.

Algumas dicas:

- Antes de treinar com todos os dados, confirme que a rede consegue decorar 20 fotografias. Se não consegue, há um erro no código;
- Veja sempre as imagens que entram na rede, depois de todas as transformações. Muitos erros descobrem-se assim;
- O OpenCV lê as imagens em BGR e o `torchvision` espera RGB. Se treinar com uma ordem e usar a outra, o programa não dá erro, só piora os resultados;
- Use no `main.py` exatamente a mesma normalização e o mesmo tamanho de imagem que usou no treino, e chame `model.eval()`;
- Não é obrigatório ter GPU: com imagens de 64x64, uma rede pequena treina em minutos num portátil. Para redes maiores, pode usar um serviço gratuito como o Google Colab.

**Nota:** este enunciado ainda vai ser revisto e pode sofrer pequenas alterações. Consulte sempre a versão online, no repositório da disciplina.

Bom trabalho!
