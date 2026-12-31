from __future__ import annotations
import torch
import torch.nn as nn

from .sts_model import Card, CombatState, Enemy, incoming_damage

CARD_F = 14
PLAYER_F = 9
ENEMY_F = 6
MAX_CARDS = 10
MAX_ENEMIES = 4


def card_feats(card: Card, state: CombatState) -> list[float]:
    return [
        card.cost / 3.0, card.damage / 20.0, card.hits / 3.0, card.block / 20.0,
        card.vuln / 3.0, card.weak / 3.0, card.strength / 3.0, card.draw / 3.0,
        card.energy_gain / 3.0, float(card.aoe), float(card.x_cost),
        float(card.type == "attack"), float(card.type == "skill"),
        (card.damage + state.strength) / 20.0,
    ]


def player_feats(state: CombatState) -> list[float]:
    alive = [e for e in state.enemies if e.alive]
    return [
        state.player_hp / 80.0, state.player_block / 30.0, state.energy / 3.0,
        state.strength / 5.0, state.weak / 3.0, state.player_vuln / 3.0,
        len(state.hand) / 10.0, sum(e.hp for e in alive) / 100.0,
        incoming_damage(state) / 50.0,
    ]


def enemy_feats(e: Enemy) -> list[float]:
    return [e.hp / 50.0, e.block / 20.0, e.intent / 20.0, e.intent_hits, e.vulnerable / 3.0, float(e.alive)]


class StsAttentionNet(nn.Module):
    """Token transformer over [CLS, player, hand cards..., enemies...].

    Every layer lets cards attend to enemies and to each other (multi-layer
    message passing); heads: state value, card choice, target choice.
    """

    def __init__(self, d: int = 64, n_heads: int = 4, n_layers: int = 3, dropout: float = 0.1):
        super().__init__()
        self.d = d
        self.player_proj = nn.Linear(PLAYER_F, d)
        self.card_proj = nn.Linear(CARD_F, d)
        self.enemy_proj = nn.Linear(ENEMY_F, d)
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        self.card_type = nn.Parameter(torch.zeros(1, 1, d))
        self.enemy_type = nn.Parameter(torch.zeros(1, 1, d))
        layer = nn.TransformerEncoderLayer(
            d_model=d, nhead=n_heads, dim_feedforward=d * 2, dropout=dropout,
            batch_first=True, norm_first=True, activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.norm = nn.LayerNorm(d)
        self.value_head = nn.Linear(d, 1)
        self.card_head = nn.Linear(d, 1)
        self.target_head = nn.Linear(d, 1)
        self.end_head = nn.Linear(d, 1)

    def forward_full(self, player, cards, card_mask, enemies, enemy_mask):
        b = player.shape[0]
        n_cards = cards.shape[1]
        h = self.player_proj(player).unsqueeze(1)
        c = self.card_proj(cards) + self.card_type
        e = self.enemy_proj(enemies) + self.enemy_type
        x = torch.cat([self.cls.expand(b, -1, -1), h, c, e], dim=1)
        pad = torch.cat([
            torch.zeros(b, 2, dtype=torch.bool, device=player.device),
            card_mask, enemy_mask,
        ], dim=1)
        out = self.norm(self.encoder(x, src_key_padding_mask=pad))
        cls_out = out[:, 0]
        card_out = out[:, 2:2 + n_cards]
        enemy_out = out[:, 2 + n_cards:]
        value = self.value_head(cls_out).squeeze(-1)
        card_logits = self.card_head(card_out).squeeze(-1).masked_fill(card_mask, -1e9)
        target_logits = self.target_head(enemy_out).squeeze(-1).masked_fill(enemy_mask, -1e9)
        end_logit = self.end_head(cls_out).squeeze(-1)
        return value, card_logits, target_logits, end_logit

    def forward(self, player, cards, card_mask, enemies, enemy_mask):
        value, card_logits, target_logits, _ = self.forward_full(player, cards, card_mask, enemies, enemy_mask)
        return value, card_logits, target_logits


def encode_state(state: CombatState, device="cpu"):
    cards = [card_feats(c, state) for c in state.hand][:MAX_CARDS]
    enemies = [enemy_feats(e) for e in state.enemies][:MAX_ENEMIES]
    n_c = len(cards)
    n_e = len(enemies)
    cards = cards + [[0.0] * CARD_F] * (MAX_CARDS - n_c)
    enemies = enemies + [[0.0] * ENEMY_F] * (MAX_ENEMIES - n_e)
    player = torch.tensor([player_feats(state)], dtype=torch.float32, device=device)
    cards_t = torch.tensor([cards], dtype=torch.float32, device=device)
    enemies_t = torch.tensor([enemies], dtype=torch.float32, device=device)
    card_mask = torch.tensor([[False] * n_c + [True] * (MAX_CARDS - n_c)], device=device)
    enemy_mask = torch.tensor([[False] * n_e + [True] * (MAX_ENEMIES - n_e)], device=device)
    return player, cards_t, card_mask, enemies_t, enemy_mask


def encode_batch(states, device="cpu"):
    rows_p, rows_c, rows_e = [], [], []
    for s in states:
        cards = [card_feats(c, s) for c in s.hand][:MAX_CARDS]
        enemies = [enemy_feats(e) for e in s.enemies][:MAX_ENEMIES]
        rows_p.append(player_feats(s))
        rows_c.append(cards + [[0.0] * CARD_F] * (MAX_CARDS - len(cards)))
        rows_e.append(enemies + [[0.0] * ENEMY_F] * (MAX_ENEMIES - len(enemies)))
    p = torch.tensor(rows_p, dtype=torch.float32, device=device)
    c = torch.tensor(rows_c, dtype=torch.float32, device=device)
    e = torch.tensor(rows_e, dtype=torch.float32, device=device)
    cm = torch.tensor([[False] * len(s.hand) + [True] * (MAX_CARDS - min(len(s.hand), MAX_CARDS)) for s in states], device=device)
    em = torch.tensor([[False] * len(s.enemies) + [True] * (MAX_ENEMIES - min(len(s.enemies), MAX_ENEMIES)) for s in states], device=device)
    return p, c, cm, e, em
