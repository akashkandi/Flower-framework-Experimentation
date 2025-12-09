"""
BERT-based Model for Amazon Review Sentiment Analysis.
"""

import torch
import torch.nn as nn
from transformers import AutoModel


class SentimentModel(nn.Module):
    """DistilBERT-based sentiment classification model"""
    
    def __init__(self, model_name: str = "distilbert-base-uncased", num_classes: int = 2):
        super(SentimentModel, self).__init__()
        self.bert = AutoModel.from_pretrained(model_name)
        self.dropout = nn.Dropout(0.3)
        self.classifier = nn.Linear(self.bert.config.hidden_size, num_classes)
    
    def forward(self, input_ids, attention_mask):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        pooled_output = outputs.last_hidden_state[:, 0]
        output = self.dropout(pooled_output)
        return self.classifier(output)


