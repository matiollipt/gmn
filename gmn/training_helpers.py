# ────────────────────────────────────────────────
# Training helpers
# ────────────────────────────────────────────────
def _link_loss(pos_scores, neg_scores):
    pos = -torch.log(torch.sigmoid(pos_scores) + 1e-15).mean()
    neg = -torch.log(1 - torch.sigmoid(neg_scores) + 1e-15).mean()
    return pos + neg


def train_epoch(model, data, optimizer):
    model.train()
    optimizer.zero_grad()
    z = model(data)
    pos_s = LinkPredictor.decode(z, data.pos_edge_label_index)
    neg_s = LinkPredictor.decode(z, data.neg_edge_label_index)
    loss = _link_loss(pos_s, neg_s)
    loss.backward()
    optimizer.step()
    return loss.item()


@torch.no_grad()
def evaluate(model, data):
    model.eval()
    z = model(data)
    pos_s = LinkPredictor.decode(z, data.pos_edge_label_index)
    neg_s = LinkPredictor.decode(z, data.neg_edge_label_index)
    y_true = torch.cat([torch.ones_like(pos_s), torch.zeros_like(neg_s)])
    y_prob = torch.sigmoid(torch.cat([pos_s, neg_s]))
    y_pred = (y_prob >= 0.5).float()
    acc = balanced_accuracy_score(y_true.cpu(), y_pred.cpu())
    auc = roc_auc_score(y_true.cpu(), y_prob.cpu())
    return acc, auc, _link_loss(pos_s, neg_s).item()
