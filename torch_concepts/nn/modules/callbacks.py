"""Lightning callbacks that schedule parts of the objective during training."""

import pytorch_lightning as pl


class LossWeightWarmup(pl.Callback):
    """Increase one :class:`~torch_concepts.nn.CompositeLoss` weight over epochs.

    The weight changes linearly from ``start`` to the value configured in the
    loss, which it reaches after ``epochs`` epochs. It is updated at the start of
    each training epoch. Validation and test always use the configured weight, so
    that their losses are comparable across epochs.

    A typical use is the KL term of a VAE, to prevent posterior collapse: with
    full weight from the start, the KL term can make the latent variables
    independent of the input. See also ``free_bits`` in
    :class:`~torch_concepts.nn.KLDivergenceLoss`.

    Args:
        term (str or int): The term to schedule, as its name in the loss's
            ``term_names`` (the class name of the term, unless the loss was given
            ``names``) or its index.
        epochs (int): Epochs taken to reach the configured weight. ``0``
            disables the schedule.
        start (float): Weight at epoch 0. Default ``0.0``.

    Example:
        >>> from torch_concepts.nn import LossWeightWarmup
        >>> callback = LossWeightWarmup(term='KLDivergenceLoss', epochs=5)
    """

    def __init__(self, term, epochs: int, start: float = 0.0):
        super().__init__()
        self.term = term
        self.epochs = int(epochs)
        self.start = float(start)
        self.index = self.target = None

    def on_train_epoch_start(self, trainer, pl_module) -> None:
        loss = pl_module.loss
        if self.target is None:
            # Read the configured weight once: from the second epoch on, the
            # stored value is whatever this callback last wrote.
            self.index = (self.term if isinstance(self.term, int)
                          else loss.term_names.index(self.term))
            self.target = float(loss.weights[self.index])
        # `epochs=0` keeps the configured weight.
        fraction = min(1.0, trainer.current_epoch / self.epochs) if self.epochs else 1.0
        weight = self.start + fraction * (self.target - self.start)
        loss.weights[self.index] = weight
        pl_module.log(f"weight_{loss.term_names[self.index]}", weight)

    def on_validation_epoch_start(self, trainer, pl_module) -> None:
        # Evaluate with the configured weight, so that checkpointing and early
        # stopping on `val_loss` do not favour the warm-up epochs.
        if self.target is not None:
            self._scheduled = pl_module.loss.weights[self.index]
            pl_module.loss.weights[self.index] = self.target

    def on_validation_epoch_end(self, trainer, pl_module) -> None:
        if self.target is not None:
            pl_module.loss.weights[self.index] = self._scheduled

    on_test_epoch_start = on_validation_epoch_start
    on_test_epoch_end = on_validation_epoch_end
