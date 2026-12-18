import csv
import os
from datetime import datetime
import tensorflow as tf

class ExperimentLogger(tf.keras.callbacks.Callback):
    """
    Logs timestamp, checkpoint epoch, model's loss name, current learning rate,
    and all training/validation metrics to CSV automatically.
    """
    def __init__(self, csv_path: str):
        super().__init__()
        self.csv_path = csv_path

    def _get_loss_name(self):
        loss = self.model.loss
        if isinstance(loss, str):
            return loss
        if hasattr(loss, 'name'):        # Для объектов Keras (MeanSquaredError, MeanAbsoluteError и т.д.)
            return loss.name
        if hasattr(loss, '__name__'):    # Для кастомных функций (например, laplace_batch_loss)
            return loss.__name__
        return str(loss)

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        file_exists = os.path.exists(self.csv_path)

        # Достаем текущий learning rate напрямую из оптимизатора
        lr = self.model.optimizer.learning_rate
        if isinstance(lr, tf.keras.optimizers.schedules.LearningRateSchedule):
            lr_val = float(lr(self.model.optimizer.iterations).numpy())
        else:
            lr_val = float(tf.keras.backend.get_value(lr))

        row = {
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'ckpt_epoch': epoch + 1,
            'loss_name': self._get_loss_name(),
            'lr': f"{lr_val:.6g}",
        }

        for k, v in logs.items():
            if k == 'lr':
                continue
            row[k] = f"{v:.6f}" if isinstance(v, float) else v

        with open(self.csv_path, mode='a', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=row.keys())
            if not file_exists:
                writer.writeheader()
            writer.writerow(row)
