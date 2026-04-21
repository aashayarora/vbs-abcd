# simple_abcdisco

A simplified ABCDisco training pipeline with:

- **Binary classifier** trained with BCE
- **Distance-correlation penalty** directly added to loss
- **Closure penalty** directly added to loss
- **No MDMM**
- **PyTorch Lightning** training + **TensorBoard** logging

## Files

- `model.py`: Lightning module and MLP model, BCE + penalty loss composition
- `trainer.py`: Lightning trainer setup (checkpointing + TensorBoard logger)
- `main.py`: config loading, ROOT data IO, preprocessing, dataloader setup, training launch

## Config expectations

This script is compatible with your existing config style (e.g. `config_boosted_run3.yaml`) and reads:

- `sig_base_path`, `bkg_base_path`
- `sig_path`, `bkg_path`
- `training_features`
- `constraint_var`
- `extra_vars` (ensures `weight` is present)
- `derived_vars` (optional mapping of `new_var: expression`, computed before preprocessing)
- `auto_include_derived_vars` (optional bool, auto-adds derived var names to `training_features`)
- `preselection` (optional)
- `learning_rate`, `batch_size`, `n_epochs`, `output`

Optional new keys:

- `derived_vars` (default `{}`), for example:

	- `delta_eta_abs: "np.abs(boosted_h_candidate_eta - boosted_v_candidate_eta)"`
	- `pt_ratio: "boosted_h_candidate_pt / (boosted_v_candidate_pt + 1e-6)"`

- `auto_include_derived_vars` (default `false`)
- `auto_include_derived_vars_transform` (default `none`), transform to apply to auto-included derived vars

- `architecture` (default `[64, 32, 16]`)
- `bce_weight` (default `1.0`)
- `disco_lambda` (default `0.0`)
- `closure_lambda` (default `0.0`)
- `closure_n_events_min` (default `10`)
- `closure_symmetrize` (default `true`)
- `use_batchnorm` (default `true`)
- `dropout` (default `0.0`)

## Run

Recommended from the `abcdiscotec` repo root:

```bash
python -m simple_abcdisco.main --config config_boosted_run3.yaml
```

Then monitor logs with TensorBoard from the configured output directory.
