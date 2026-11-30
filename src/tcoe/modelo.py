"""EmotionCGRU: bloque convolucional + GRU bidireccional (notebooks 4.3 y 4.4).

La arquitectura es la misma de los notebooks. La única diferencia es que el
tamaño de entrada de la GRU se calcula a partir del alto del tensor, así el
mismo modelo sirve para MFCC [3, 13, 51] y para Mel-Delta-Cóclea [3, 60, 51].
"""

from __future__ import annotations

import torch
import torch.nn as nn


class EmotionCGRU(nn.Module):
    def __init__(self, num_classes: int, alto_entrada: int, classifier_dropout: float = 0.5,
                 gru_hidden: int = 64, gru_layers: int = 2):
        super().__init__()
        self.cnn = nn.Sequential(
            # Bloque 1 — se reduce la frecuencia, el tiempo queda intacto
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(2, 1)),
            # Bloque 2
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(2, 1)),
            nn.Dropout2d(0.1),
            # Bloque 3
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Dropout2d(0.25),
        )
        alto_salida = (alto_entrada // 2) // 2          # dos MaxPool (2, 1)
        self.gru_input_size = 64 * alto_salida           # 13 -> 3 => 192 ; 60 -> 15 => 960

        self.bigru = nn.GRU(
            input_size=self.gru_input_size,
            hidden_size=gru_hidden,
            num_layers=gru_layers,
            bidirectional=True,
            batch_first=True,
            dropout=0.25,
        )
        self.classifier = nn.Sequential(
            nn.Linear(gru_hidden * 2, 64),
            nn.ReLU(),
            nn.BatchNorm1d(64),
            nn.Dropout(classifier_dropout),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.cnn(x)                                    # (B, 64, F', T)
        b, c, f, t = x.size()
        x = x.permute(0, 3, 1, 2).contiguous().view(b, t, c * f)   # (B, T, 64·F')
        salida, _ = self.bigru(x)
        return self.classifier(salida.mean(dim=1))         # pooling temporal promedio
