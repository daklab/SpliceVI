# SpliceVI

SpliceVI is a multimodal variational autoencoder that jointly models **gene expression** and **alternative splicing** (junction usage / PSI) from single-cell data. It learns a joint low-dimensional latent space from both modalities, which is used to impute junction usage and to test for differential splicing and expression.

SpliceVI follows the same overall architecture and inherits the same scvi-tools mixins as [MultiVI](https://docs.scvi-tools.org/en/1.3.3/user_guide/models/multivi.html) (Ashuach et al., 2023), which jointly models RNA-seq and chromatin accessibility. The key difference is that the ATAC branch is replaced throughout by a **splicing-specific branch**, with a missingness-aware encoder, a splicing-specific decoder, and splicing likelihoods (Binomial / Beta-Binomial / Dirichlet-Multinomial) for the junction counts within each ATSE. A second difference is that both decoders also take three per-cell depth values (genes detected, junctions observed and library size) to account for sequencing depth directly. These never enter the encoders, so the latent space does not have to encode depth ([Depth inputs to the decoders](#depth-inputs-to-the-decoders)). The DE/DS analysis API mirrors MultiVI's, with `get_normalized_splicing` and `differential_splicing` replacing the accessibility equivalents.

> Ashuach T, Gabitto MI, Koodli RV, Saldi G-A, Jordan MI, Yosef N. *MultiVI: deep generative model for the integration of multimodal data.* Nature Methods 20, 1222–1231 (2023).

---

## Model overview

SpliceVI uses two separate encoder branches, one for gene expression and one for splicing, whose posteriors are mixed into a joint latent space. Two decoder branches reconstruct each modality from the joint latent.

```
Gene expression ──► GE Encoder ──► q(z|x_e) ──┐
                                                ├──► Mix ──► z ──► GE Decoder ──► x_e
Splicing (PSI) ───► Splice Encoder ──► q(z|x_s) ─┘              └──► Splice Decoder ──► x_s
```

Both decoders also take the cell's depth values and, optionally, a batch covariate, alongside the joint latent.

### Depth inputs to the decoders

Three per-cell depth values, log(1 + genes detected), log(1 + junctions observed) and log(1 + library size), standardized with constants from the training cells, enter the first layer of both decoders (`decoder_depth_covariates=True`, the default). They never enter the encoders, so the latent does not have to encode sequencing depth to reconstruct the data. In the paper, the depth inputs were fixed at the training mean for comparisons between groups of cells and when the model was transferred to another dataset, so decoded expression and junction usage are compared at a common depth. `finetune_decoders` fixes them at the reference training mean. `differential_splicing` and `differential_expression` fix them by default at their mean over the cells of `adata`, which on the training data is the training mean (`fix_depth_inputs=True`, see [Differential Expression & Splicing](../outputs/differential-splicing.md)).

### Splicing encoder

Because splicing observations are highly sparse (many junctions are unobserved in a given cell), SpliceVI uses a **missingness-aware partial encoder** (`PartialEncoderEDDIFaster`). The design draws inspiration from the [EDDI framework](https://arxiv.org/abs/1809.11142) (Ma et al., 2019), which handles pervasive missing values in VAEs using feature embeddings and exchangeable neural networks (see also the [SpliceVI preprint](https://doi.org/10.1101/2025.11.26.690853)). The encoder works in three steps.

1. Embeds each *observed* junction independently via a shared $h$ network. By default (`psi_input="deviation"`) the
   input is how much the junction's usage in the cell differs from its usage across the training cells
   (read-weighted), so that which junctions are detected carries little signal by itself
2. Pools the per-junction embeddings across all observed junctions in a cell (divided by a fixed number, the median
   number of observed junctions per training cell)
3. Maps the pooled representation through an MLP to produce posterior statistics $(\mu, \sigma^2)$

Unobserved junctions are left out of the input rather than set to zero, so no values are imputed at the input.

### Splicing likelihood

Three options are supported.

| Option | Description |
|--------|-------------|
| `binomial` | Simple binomial over junction read counts |
| `beta_binomial` | Beta-binomial with a learned per-junction concentration $\phi_j$ |
| `dirichlet_multinomial` | Dirichlet-multinomial over the junctions of each ATSE, with a learned concentration per ATSE, so junction probabilities within an ATSE sum to 1 |

The default, used for the paper's models, is `dirichlet_multinomial`.

### Modality mixing

The two per-modality posteriors are combined into a single joint posterior before sampling. The mixing strategy is controlled by the `modality_weights` argument. `equal`, `universal` and `cell` are the options of MultiVI.

| Option | Description |
|--------|-------------|
| `equal` | Fixed 50/50 average (default) |
| `universal` | One global learned weight per modality |
| `cell` | Per-cell learned weights |
| `per_dimension_weighted_average` | One learned splicing weight per latent dimension, with mean weight 0.5 |
| `concatenate` | Concatenate both latents (no mixing, doubled latent size) |

---

## Architecture

| Component | Default | Options |
|-----------|---------|---------|
| Splicing encoder | `partial` | `vanilla`, `partial` |
| Splicing decoder | `vanilla` | `vanilla`, `linear` |
| Expression decoder | `vanilla` | `vanilla`, `linear` |
| Splicing likelihood | `dirichlet_multinomial` | `binomial`, `beta_binomial`, `dirichlet_multinomial` |
| Latent distribution | `normal` | `normal`, `ln` |

---

## Key hyperparameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `n_latent` | 30 | Joint latent dimensionality |
| `n_hidden` | auto | Width of encoder/decoder MLPs |
| `n_layers_encoder` | 2 | Depth of encoder networks |
| `dropout_rate` | 0.01 | Dropout in MLPs |
| `code_dim` | 64 | Per-junction embedding size (partial encoder) |
| `h_hidden_dim` | 128 | Hidden width of per-junction $h$ network |
| `encoder_hidden_dim` | 128 | Hidden width of the post-pooling MLP |
| `psi_input` | `deviation` | Partial-encoder input, the junction usage minus its population usage (`raw` uses the usage itself) |
| `decoder_intercept_init` | `population` | Splicing-decoder bias starts at the population junction usage |
| `decoder_depth_covariates` | `True` | Depth inputs (detected genes, observed junctions, library size) into both decoders |
| `modality_penalty` | `None` | Alignment penalty between the two posteriors (`Jeffreys`, `MMD`) |
| `variance_mixing` | `squared` | How the two posterior variances combine into the joint variance |

These defaults are the settings of the paper's models. `SPLICEVI.preset("paper")` returns the same values, including
the training settings. As in the paper, `differential_splicing` and `differential_expression` fix the decoders' depth
inputs at one common value for every cell by default (`fix_depth_inputs=True`).

---

## API reference

::: splicevi.SPLICEVI
