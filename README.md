# 🌊 ADT_MEB_python

Projeto em **Python** para processamento e análise de dados de **ADT (Absolute Dynamic Topography)**, com foco em aplicações oceanográficas e estudo do nível do mar.

Este repositório reúne scripts e rotinas para leitura, manipulação, extração e análise de dados (ex: arquivos `.mat`, NetCDF ou similares), permitindo avaliar variações espaciais e temporais da topografia dinâmica absoluta.

---

## 📌 Objetivos do Projeto

- Processar dados de **ADT**
- Realizar análises temporais e espaciais
- Extrair séries temporais em pontos específicos
- Gerar mapas e gráficos para estudos oceanográficos
- Automatizar rotinas de tratamento de dados

---

## 🗂 Estrutura do Repositório

O repositório contém:

- `mapa_estatisticas_adt.py`: estatísticas espaciais e mapas de tendência da ADT.
- `series_temporais_adt.py`: séries temporais de oito pontos selecionados.
- `series_temporais_adt_estatisticas.py`: séries temporais e estatísticas agregadas dos oito pontos.
- `series_temporais_adt_filtrada.py`: séries filtradas com três passadas e ajuste linear.
- `series_temporais_adt_com_filtro.py`: dados originais e filtrados, com ajuste linear dos dados originais.
- `series_temporais_adt_r2.py`: séries temporais com tendência e coeficiente de determinação.
- `adt_11y_sel.mat`: dados auxiliares em formato MATLAB v7.3.

---

## ⚙️ Requisitos

Recomenda-se utilizar Python **3.8+**.

As dependências usadas pelos scripts estão listadas em `requirements.txt`:

- `numpy`
- `h5py`
- `matplotlib`
- `cartopy`
- `pandas`
- `scipy`

---

## 📦 Instalação

Clone o repositório:

```bash
git clone https://github.com/hugopl1991/ADT_MEB_python.git
cd ADT_MEB_python
pip install -r requirements.txt
```

---

## 📄 Licença

Este projeto está licenciado sob a [Licença MIT](LICENSE).
