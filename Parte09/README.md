Parte 09 - SAVI
==============
Miguel Riem Oliveira <mriem@ua.pt>
2026-2027

# Sumário

Introdução ao PyTorch: classificação de fotografias de animais com redes neuronais

# Introdução

No trabalho 1 o seu sistema aprendeu a dizer **onde** está cada caixa. No trabalho 2 vai dizer **o que está lá dentro**, a partir das fotografias impressas nas faces. Para isso precisa de um classificador de imagens.

Nesta aula aprende a construir um classificador, com um problema diferente: reconhecer **animais** em fotografias. No trabalho vai ter de adaptar o que aprendeu a outro dataset, com outra organização e outras dificuldades.

| Aula | O que se faz |
|---|---|
| Parte 09 (esta) | Ler os dados, definir uma rede, treiná-la, avaliá-la e trocá-la por uma melhor |
| Parte 10 | Continuar a melhorar a rede e começar o trabalho 2 |

Guarde o código que escrever hoje num repositório: vai precisar dele na próxima aula.

## Como se organiza um programa em PyTorch

| Peça | Para que serve | Exercício |
|---|---|---|
| `Dataset` | Lê os dados e devolve um exemplo de cada vez: imagem e _label_ | 1 |
| `Model` | Define as camadas da rede e o caminho dos dados através delas | 2 e 5 |
| `Trainer` | Treina: compara as previsões com os _labels_ e corrige os pesos, muitas vezes | 3 |
| Avaliação | Mede o resultado em dados que a rede nunca viu | 4 |

## Preparação (antes da aula)

1. Instale as bibliotecas num ambiente virtual:

   ```
   pip install torch torchvision torchinfo scikit-learn matplotlib seaborn tqdm colorama pillow
   ```

   Não precisa de GPU: cada treino desta aula demora entre alguns segundos e poucos minutos, conforme o portátil. Se tiver uma placa NVIDIA, escolha em [pytorch.org](https://pytorch.org/get-started/locally/) o comando de instalação para o seu computador.

2. Descomprima o ficheiro [animals.zip](animals.zip) (39 MB), que está nesta pasta do repositório, para `~/datasets`. No fim, tem de existir a pasta `~/datasets/animals/horse`. As fotografias são para uso nesta disciplina: não as publique, nem as ponha no seu repositório.

3. Confirme que está tudo a funcionar:

   ```python
   import torch
   print('Versão do PyTorch:', torch.__version__)
   print('GPU disponível:', torch.cuda.is_available())
   ```

# Exercícios

## Exercício 1 - ler os dados com a classe Dataset

O dataset tem 400 fotografias de cada um de 10 animais, retiradas do dataset [Animals-10](https://www.kaggle.com/datasets/alessiocorrado99/animals10). Cada animal tem a sua pasta, e o nome da pasta é o _label_:

```
animals/
    butterfly/000.jpg
              001.jpg
              ...
    cat/
    chicken/
    cow/
    dog/
    elephant/
    horse/
    sheep/
    spider/
    squirrel/
```

Nesta aula usam-se **5 animais**, para os treinos serem rápidos: `butterfly`, `chicken`, `elephant`, `horse` e `spider`.

**a)** Crie o ficheiro `dataset.py` com uma classe `Dataset`, que herda de `torch.utils.data.Dataset`. Tem de ter três métodos:

- `__init__`: percorre as pastas e guarda a lista de exemplos, cada um com o caminho da fotografia e o _label_;
- `__len__`: devolve o número de exemplos;
- `__getitem__`: recebe um índice e devolve a imagem e o _label_.

As redes trabalham com números, por isso o _label_ é o índice do animal, de 0 a 4. Defina a lista dos animais num só sítio do programa, para ser fácil mudá-la.

**b)** As fotografias têm tamanhos diferentes, e a rede precisa que sejam todas iguais. Em `__getitem__`, abra a imagem com a biblioteca PIL, recorte o maior quadrado que cabe no centro e reduza-o para 64x64. Porque não se deve reduzir diretamente para 64x64?

**c)** Converta a imagem num tensor com as transformações do `torchvision`:

```python
transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor(),
    transforms.Normalize([0.5] * 3, [0.5] * 3)])
```

Imprima o tamanho do tensor e os seus valores mínimo e máximo. O que significa cada uma das três dimensões? Em que difere da ordem usada pelo OpenCV?

**d)** Divida os dados em três conjuntos, com um parâmetro que indica qual deles se quer ler:

| Conjunto | Parte dos dados | Para que serve |
|---|---|---|
| Treino | 70% | Ajustar os pesos da rede |
| Validação | 20% | Escolher entre alternativas, durante o desenvolvimento |
| Teste | 10% | Medir o resultado final, uma única vez |

Baralhe a lista de exemplos e dê os primeiros 70% ao treino, os 20% seguintes à validação e os restantes ao teste. Use uma semente fixa ao baralhar, por exemplo `random.Random(0).shuffle(examples)`. O que aconteceria se a divisão fosse diferente de cada vez que corre o programa? E porque é preciso baralhar? A função `glob.glob` não garante a ordem dos ficheiros: porque é preciso ordenar a lista antes de a baralhar, mesmo com a semente fixa?

**e)** Desenhe um mosaico de 5x5 com fotografias de treino escolhidas ao acaso, com o _label_ por cima. Para ver as cores certas, tem de aplicar a transformação inversa. A normalização calcula $y = (x - mean) / std$. Qual é a inversa?

Olhe com atenção. Que animais lhe parecem fáceis de confundir?

## Exercício 2 - definir uma rede com a classe Model

**a)** Crie o ficheiro `model.py` com uma classe `ModelFullyConnected`, que herda de `nn.Module`. Tem dois métodos: `__init__`, onde se criam as camadas, e `forward`, que define o caminho dos dados. Implemente esta rede, só com camadas em que cada neurónio está ligado a todos os da camada anterior (_fully connected_):

| Camada | Tamanho da saída |
|---|---|
| Entrada: N imagens | N x 3 x 64 x 64 |
| Imagem posta em linha, com `x.view(x.size(0), -1)` | N x 12288 |
| `nn.Linear(12288, 512)` e `nn.ReLU()` | N x 512 |
| `nn.Linear(512, 128)` e `nn.ReLU()` | N x 128 |
| `nn.Linear(128, 5)` | N x 5 |

**b)** Quantos parâmetros tem a rede? Faça a conta à mão e confirme com:

```python
sum(p.numel() for p in model.parameters())
```

**c)** Passe uma imagem pela rede. A rede recebe sempre um conjunto de imagens (_batch_), mesmo que seja só uma: use `image.unsqueeze(0)` para passar de 3x64x64 para 1x3x64x64.

**d)** Aos 5 valores de saída chama-se **logits**. Converta-os em probabilidades com a função _softmax_ e confirme que a soma é 1:

$$p_i = \frac{e^{z_i}}{\sum_j e^{z_j}}$$

**e)** A categoria prevista é a que tem maior probabilidade (`argmax`). Corra o programa várias vezes. Porque é que a resposta muda, se a imagem é a mesma?

## Exercício 3 - treinar com a classe Trainer

Treinar é repetir quatro passos: prever, medir o erro, calcular como cada peso contribuiu para o erro (_backpropagation_) e corrigir os pesos. Repare na semelhança com a otimização da Parte 05: há parâmetros, uma função de custo e um otimizador.

A grande diferença está no **modelo**:

- Na otimização, o modelo é normalmente desenhado para o problema. Na Parte 05 sabíamos que os pontos seguiam uma reta, e por isso bastavam dois parâmetros, cada um com um significado;
- Numa rede neuronal, o modelo é **genérico**, inspirado de forma muito simplificada nos neurónios do cérebro. A mesma rede tanto pode aprender a distinguir cavalos de aranhas como algarismos: o que a adapta ao problema são os dados de treino.

O preço de um modelo genérico é precisar de muitos parâmetros (aqui, mais de seis milhões) e de muitos exemplos, e de os parâmetros, um a um, não terem um significado que se consiga interpretar.

**a)** Crie o ficheiro `trainer.py` com uma classe `Trainer`. No construtor, crie:

- Um `DataLoader` para o treino e outro para a validação, que juntam os exemplos em _batches_ de 64. Só o de treino deve baralhar os exemplos (`shuffle=True`);
- A função de custo `nn.CrossEntropyLoss`, que recebe os logits e o _label_ certo. **Aplica o _softmax_ internamente, por isso não o aplique antes;**
- O otimizador `torch.optim.Adam`, com um _learning rate_ de 0,001.

A função de custo é $-\ln(p)$, em que $p$ é a probabilidade que a rede deu à categoria certa. Que valor espera antes do treino, quando a rede responde ao acaso? Confirme.

**b)** Escreva o método que percorre uma vez todos os dados de treino. A cada passagem completa chama-se uma **época**. O centro do ciclo são estas cinco linhas:

```python
predicted_logits = self.model.forward(image_tensor)
batch_loss = self.loss(predicted_logits, label_tensor)
self.optimizer.zero_grad()
batch_loss.backward()
self.optimizer.step()
```

O que faz cada uma? O que aconteceria sem o `zero_grad()`?

**c)** Antes de treinar com todos os dados, confirme que o código está certo: treine só com 20 fotografias, durante 50 épocas. A _loss_ de treino deve ficar perto de zero, porque qualquer rede consegue decorar 20 exemplos. Se não ficar, há um erro no código.

**d)** Escreva o método que calcula a _loss_ na validação. Antes do ciclo, chame `self.model.eval()`, que põe a rede em modo de avaliação. Aqui não se corrigem pesos, por isso não há `backward()` nem `step()`. No início do treino de cada época, volte a chamar `self.model.train()`.

**e)** Treine durante 20 épocas, com todos os dados, e desenhe as curvas da _loss_ de treino e de validação. A biblioteca `tqdm` mostra o progresso na consola. Na figura, a linha tracejada marca a época com a menor _loss_ de validação.

![alt text](docs/training_fully_connected.png)

A _loss_ de treino continua a descer, mas a de validação começa a subir ao fim de poucas épocas. Porquê? A este efeito chama-se **_overfitting_**.

**f)** Experimente _learning rates_ de 0,1 e de 0,00001. O que acontece em cada caso?

## Exercício 4 - avaliar o resultado

**a)** A última época não é necessariamente a melhor. Durante o treino, sempre que a _loss_ de validação atinge um novo mínimo, grave os pesos da rede num ficheiro `best.pt` (a isto chama-se um _checkpoint_):

```python
d = {'model_name': ..., 'epoch_idx': epoch_idx, 'model_state_dict': self.model.state_dict()}
torch.save(d, self.best_file)
```

No fim do treino, volte a carregar esses pesos com `torch.load` e `load_state_dict`.

Durante o treino só se usou a _loss_: é ela que o otimizador reduz, e é por ela que se escolhe a melhor época. As medidas das alíneas seguintes são mais fáceis de interpretar, e calculam-se **uma vez, no fim**, com a rede já treinada.

**b)** Calcule a _accuracy_ (fração de respostas certas) no conjunto de **teste**. Uma rede que respondesse ao acaso acertaria em 20%. Com a `ModelFullyConnected` obteve-se entre 39% e 51%, conforme a divisão dos dados, que é sorteada.

**c)** Calcule e desenhe a **matriz de confusão**: cada linha é uma categoria verdadeira, cada coluna uma categoria prevista.

![alt text](docs/confusion_matrix_fully_connected.png)

Que animais se confundem? Faz sentido, olhando para o mosaico do Exercício 1?

**d)** Para cada categoria, obtenha da matriz:

- **TP** (_true positives_): fotografias da categoria, bem classificadas. Estão na diagonal;
- **FP** (_false positives_): fotografias de outras categorias, classificadas como desta. São o resto da coluna;
- **FN** (_false negatives_): fotografias da categoria, classificadas como de outra. São o resto da linha.

E a partir deles:

$$Precision = \frac{TP}{TP + FP} \qquad Recall = \frac{TP}{TP + FN} \qquad F_1 = \frac{2 \cdot Precision \cdot Recall}{Precision + Recall}$$

Confirme os seus valores com `sklearn.metrics.classification_report`. Dê um exemplo de uma categoria com _precision_ alta e _recall_ baixo, e explique por palavras o que isso quer dizer.

Tem agora o programa completo: lê os dados, treina, guarda a melhor rede e mede o resultado. A partir daqui pode tentar melhorar, e saber se melhorou.

## Exercício 5 - melhorar a rede: redes convolucionais

A primeira melhoria é uma rede mais adequada a imagens. O resto do programa fica igual: só muda o modelo.

Ao pôr a imagem em linha, a `ModelFullyConnected` perde a noção de que píxeis são vizinhos. Se o cavalo aparecer uns píxeis mais ao lado, é para ela uma imagem completamente diferente. As redes convolucionais (CNN) resolvem isto: em vez de ligar tudo a tudo, aplicam filtros pequenos a toda a imagem, como os da Parte 02. A diferença é que os valores dos filtros são **aprendidos**.

![alt text](docs/typical_cnn.png)

Figura: [Aphex34](https://commons.wikimedia.org/wiki/File:Typical_cnn.png), CC BY-SA 4.0. Ao longo da rede, a imagem fica mais pequena, mas com mais canais (_feature maps_). No fim, uma rede _fully connected_ dá a resposta.

**a)** Implemente a classe `ModelConvNet`. Cada bloco tem uma convolução com filtros 3x3 (`padding=1`, para manter o tamanho), uma ReLU e um `nn.MaxPool2d(2)`, que reduz a imagem para metade:

| Camada | Tamanho da saída |
|---|---|
| Entrada | N x 3 x 64 x 64 |
| Convolução com 32 filtros, ReLU, _pooling_ | N x 32 x 32 x 32 |
| Convolução com 64 filtros, ReLU, _pooling_ | N x 64 x 16 x 16 |
| Convolução com 128 filtros, ReLU, _pooling_ | N x 128 x 8 x 8 |
| Posta em linha | N x 8192 |
| `nn.Linear(8192, 128)`, ReLU, `nn.Dropout(0.5)` | N x 128 |
| `nn.Linear(128, 5)` | N x 5 |

![alt text](docs/model_conv_net.png)

O _dropout_ desliga ao acaso metade dos neurónios em cada passo do treino. Obriga a rede a não depender de poucos neurónios e reduz o _overfitting_.

**b)** Acrescente ao programa um argumento para escolher a rede, e guarde os resultados de cada uma numa pasta diferente.

**c)** Treine a nova rede e compare as curvas com as da anterior.

![alt text](docs/training_conv_net.png)

**d)** Avalie a nova rede com o código do Exercício 4. Com cinco divisões diferentes dos dados, obteve-se:

| Rede | _Accuracy_ de teste |
|---|---|
| `ModelFullyConnected` | 39% a 51% |
| `ModelConvNet` | 65% a 78% |

![alt text](docs/confusion_matrix_conv_net.png)

Compare as duas matrizes de confusão. Que erros desapareceram? Quais ficaram?

**e)** Qual das duas redes tem mais parâmetros? E qual demora mais tempo a treinar? Porque não é a mesma?

**f)** Se tiver tempo, volte a treinar com os **10 animais**. Se a lista estiver definida num só sítio, basta mudá-la. A _accuracy_ sobe ou desce? Que valor teria uma rede que respondesse ao acaso, com 5 e com 10 animais?

## Exercício 6 - as suas fotografias

**a)** Arranje duas ou três fotografias destes animais, tiradas por si ou encontradas na internet. Escreva um programa que carrega a rede guardada no Exercício 5 e diz que animal está em cada uma, com as probabilidades. A rede continua a acertar?

**Atenção:** as fotografias têm de ser preparadas exatamente como no treino, com o mesmo recorte, o mesmo tamanho e a mesma normalização.

**b)** Experimente agora com a fotografia de um gato, animal que a rede nunca viu no treino. O que responde? E com que probabilidade? O que seria preciso para a rede poder responder "não sei"?

# O que vem a seguir: as caixas

Esta é a diferença entre o que fez hoje e o trabalho 2. Uma rede igual à do Exercício 5 foi treinada com fotografias limpas de produtos, e acertou em 91% das fotografias de teste. Depois pediu-se-lhe que reconhecesse os mesmos tipos de produtos nas faces das caixas, vistas pela câmara do simulador. Acertou em 24%:

![alt text](docs/boxes.png)

Fotografias de produtos: [Amazon Berkeley Objects](https://amazon-berkeley-objects.s3.amazonaws.com/index.html), CC BY 4.0. Por cima de cada imagem está o _label_ verdadeiro e, por baixo dele, a resposta da rede. O que mudou entre as fotografias e as caixas? Escreva uma lista de todas as diferenças que consegue ver e, para cada uma, pense como poderia mudar as fotografias **de treino** para que a rede aprendesse a lidar com ela.

**Traga esta lista para a próxima aula.**

# Para casa

Antes da próxima aula:

1. Acabe os exercícios. A Parte 10 parte deste código, e tenta melhorar o seu resultado;
2. Leia o enunciado do trabalho 2 e experimente o simulador novo, assim que forem publicados;
3. Opcional: registe os treinos na plataforma [Weights & Biases](https://docs.wandb.ai/quickstart/), muito usada para comparar experiências.

# O que aprendemos nesta aula

- A estrutura de um programa em PyTorch: `Dataset`, `Model`, `Trainer` e avaliação;
- Treino, validação e teste têm papéis diferentes;
- O ciclo de treino: prever, medir o erro, calcular os gradientes e corrigir os pesos;
- O que é o _overfitting_, como se vê nas curvas e como se guarda a melhor época;
- Como se lê uma matriz de confusão, e o que medem a _precision_, o _recall_ e o _F1-score_;
- Porque são as redes convolucionais melhores para imagens;
- Um bom resultado no teste só vale para dados parecidos com os do teste.
