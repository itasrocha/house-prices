# 🏠 Previsão de Preços de Imóveis usando Redes Neurais (MLP)

Este projeto foi desenvolvido como parte da disciplina de **Inteligência Computacional**. O objetivo é prever o preço de venda de casas (`SalePrice`) com base em diversas características dos imóveis, utilizando uma Rede Neural Perceptron Multicamadas (MLP).

## 🧠 Arquitetura do Modelo

O modelo foi construído utilizando **PyTorch** e possui as seguintes características:

- **Camadas Ocultas:** 5 camadas com tamanhos decrescentes (4096, 2048, 1024, 512, 256 neurônios).
- **Funções de Ativação:** Combinação de `GELU` nas primeiras camadas e `Tanh` nas finais.
- **Otimizador:** Adam (Learning Rate: 0.000001).
- **Tratamento de Dados:** One-Hot Encoding para variáveis categóricas, preenchimento de valores nulos e normalização Min-Max.

## 🛠️ Tecnologias Utilizadas

- Python 3
- PyTorch (Deep Learning)
- Pandas & NumPy (Manipulação de dados)
- Scikit-Learn (Pré-processamento)
- Plotly & Matplotlib (Visualização de dados e métricas)

## 🚀 Como executar o projeto

1. Clone este repositório:

   ```bash
   git clone https://github.com/itasrocha/house-prices.git
   ```

2. Instale as dependências:

   ```bash
   pip install torch pandas numpy scikit-learn matplotlib plotly
   ```

3. Certifique-se de colocar o arquivo `train.csv` dentro da pasta `data/`.
4. Execute o notebook `RNA.ipynb` na pasta `notebooks/` utilizando o Jupyter Notebook ou Google Colab.

## 📊 Resultados

![Graph](screenshots/loss-graph.png)

Ao final do treinamento (500 épocas), o modelo avalia sua performance com base no Erro Médio Absoluto (MAE), exibindo gráficos interativos da convergência do erro de treino e teste.

O projeto gera dois tipos de visualizações ao final do treinamento:

1. Gráfico de Perda (Loss): Mostra a evolução do erro de treino vs. erro de teste ao longo das épocas.

2. Histograma de Distribuição: Compara a distribuição dos valores reais (Originais) com os valores previstos (Predicted) para validar a precisão do modelo.
