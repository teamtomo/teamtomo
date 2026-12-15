# Acknowledgements

- **MissAlignment** (Marten L. Chaillet, Joyce van Loenhout, Miguel R. Leung,
  Alister Burt, Dimitry Tegunov; https://github.com/warpem/miss-alignment,
  BSD-3-Clause) defines the self-supervised misalignment scoring method and the
  `Compact3DConvNet` architecture ported here.
- **easymode** (Mart G. F. So-Last; https://github.com/mgflast/easymode) trained
  the general-purpose networks on 54 datasets from the easymode training
  collection. Its `easymode score` command defines the tomogram-level scoring
  procedure reproduced here. The weights are Mart So-Last's, are fetched at runtime from
  https://huggingface.co/mgflast/easymode-v2 (revision
  `709480cd98f050e5e978da7b98064dcfd3a7a32a`), are not redistributed, and are
  licensed GPL-3.0 according to their model card.

easymode's GPL-3.0 source was used only as an external, unmodified reference
for checking numerical parity; none of it is included in this package.
