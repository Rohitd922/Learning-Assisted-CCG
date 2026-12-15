# Capital-budgeting optimizer provenance

The selected V18 checkpoint is epoch 17. Its historical ranking fine-tuning used **`torch.optim.Adam`**, with the default **zero weight decay**, and did not enable decoupled weight decay. The retained script is unchanged. The model checkpoint contains parameter tensors, not an optimizer resume state.

The separate August 22 MSE warm model is identified by SHA-256 `474fec57c8405632fd2fa32c38f5719d8775b0df9c4238e35c1924686ea84c58`; the ranking configuration binds that same digest. Its saved history identifies zero-based restart 2, epoch 317, as the best validation model. **The warm run's historical optimizer class, weight decay and decoupled setting remain unresolved.** Its saved configuration, metrics and history omit those fields, and the source revision at its launch was not recovered. The currently released MSE script uses Adam with the same defaults; this alone does not establish its historical optimizer.

[capital_optimizer.json](capital_optimizer.json) records artifact hashes, launch settings, selection records, known values and explicit nulls. The ranking source was recovered from a saved creation record at `2026-09-18T17:26:57.838Z`; its SHA-256 is identical to the retained [ranking script](../../experiment_capital_budgeting/scripts/03c_train_v18_scaleaware_ranking.py). The matching launch at `17:28:47.880Z` and successful completion output identify 22 epochs, 32 decision groups per batch, learning rate `0.0007`, seed `74001`, and selected epoch 17. This connection uses historical execution evidence as well as the current source.

The private execution journal remains private. Only its digest, record locations and extracted training facts are released. [The compact pretraining output](capital_pretraining_output.txt) retains three original restart measurements from the archived pipeline log. The public checker verifies the extracted source binding, checkpoint/data lineage, configuration and saved selection history; it cannot independently inspect the private journal or recover missing optimizer state.

The historical ranking call omits both `weight_decay` and `decoupled_weight_decay`; no parameter-group override or optimizer-state load appears in the recovered source. Zero and false therefore describe constructor-default semantics, not serialized optimizer fields. The [PyTorch 2.9 Adam documentation](https://docs.pytorch.org/docs/2.9/generated/torch.optim.Adam.html) specifies those defaults. The exact historical PyTorch build was not recovered.

```sh
python -m training.verify_capital_optimizer --check
python -m unittest training.test_capital_optimizer -q
```

These commands use the Python standard library and perform no inference, training or optimization. The original scripts, checkpoints, configurations and histories are preserved byte for byte. See [Training](../README.md) for portable retraining commands and limits.
