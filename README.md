# 🚗 Détection d'Accidents Automobiles — YOLOv3 + OpenCV + Anomaly Detection

La détection d'accidents sur caméra de surveillance, c'est un problème de Computer Vision
appliqué à la sécurité automobile. L'idée n'est pas juste de "voir" les voitures, mais de
comprendre ce qui se passe entre elles — et de reconnaître les patterns qui précèdent ou
constituent un accident : décélération brutale, changement de trajectoire anormal, collision.

Ce projet implémente un système end-to-end : détection des véhicules avec YOLOv3, tracking
par centroïde entre les frames, puis calcul d'un score d'anomalie composite sur 3 dimensions.

---

## Architecture du système de détection

```
  Vidéo CCTV (mp4 / stream)
          │
          │  Frame extraction (OpenCV)
          ▼
  ┌──────────────────────────────────────┐
  │         Détection d'objets           │
  │              YOLOv3                  │
  │                                      │
  │  - Chargement poids pré-entraînés   │
  │  - Détection : voitures, camions,   │
  │    motos, piétons                   │
  │  - NMS threshold : 0.6              │
  │  - IoU threshold : 0.4              │
  │  - Bounding boxes + classes         │
  └─────────────────┬────────────────────┘
                    │
                    │  Bounding boxes par frame
                    ▼
  ┌──────────────────────────────────────┐
  │          Centroid Tracker            │
  │                                      │
  │  - ID unique par objet détecté       │
  │  - Suivi des centroïdes frame→frame  │
  │  - Historique des positions (queue)  │
  │  - Gestion apparition/disparition    │
  └─────────────────┬────────────────────┘
                    │
                    │  Trajectoires des objets
                    ▼
  ┌──────────────────────────────────────┐
  │       Anomaly Detection Engine       │
  │                                      │
  │  Dimension 1: Accélération           │
  │  Dimension 2: Trajectoire            │
  │  Dimension 3: Changement d'angle     │
  │                                      │
  │  → Score composite ∈ [0, 1]          │
  │  → Seuil 0.5 → ACCIDENT DÉTECTÉ     │
  └──────────────────────────────────────┘
```

---

## Calcul du score d'anomalie composite

```python
import numpy as np

class AnomalyDetector:

    def acceleration_anomaly(self, positions_before, positions_after):
        """
        Détecte les décélérations/accélérations brutales lors d'un overlap.
        Score élevé = changement d'accélération anormal.
        """
        acc_before = np.linalg.norm(np.diff(positions_before, axis=0), axis=1).mean()
        acc_after  = np.linalg.norm(np.diff(positions_after,  axis=0), axis=1).mean()

        delta = abs(acc_before - acc_after)
        score = min(delta / self.ACC_THRESHOLD, 1.0)
        return score

    def trajectory_anomaly(self, traj_a, traj_b):
        """
        Détecte les collisions par changement brutal d'angle de trajectoire.
        Un angle entre trajectoires en dehors de [10°, 170°] est suspect.
        """
        dir_a = traj_a[-1] - traj_a[0]
        dir_b = traj_b[-1] - traj_b[0]

        cos_angle = np.dot(dir_a, dir_b) / (
            np.linalg.norm(dir_a) * np.linalg.norm(dir_b) + 1e-6
        )
        angle = np.degrees(np.arccos(np.clip(cos_angle, -1, 1)))

        # Trajectoires qui se croisent brutalement = anomalie
        score = 1.0 if not (10 < angle < 170) else 0.0
        return score

    def angle_change_anomaly(self, trajectory):
        """
        Détecte les changements brusques de direction frame à frame.
        """
        if len(trajectory) < 3:
            return 0.0

        angles = []
        for i in range(1, len(trajectory) - 1):
            v1 = trajectory[i]     - trajectory[i-1]
            v2 = trajectory[i+1]   - trajectory[i]
            cos = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-6)
            angles.append(np.arccos(np.clip(cos, -1, 1)))

        max_change = max(angles) if angles else 0
        return min(max_change / self.ANGLE_THRESHOLD, 1.0)

    def composite_score(self, acc_score, traj_score, angle_score):
        """
        Score final pondéré. Si > 0.5 → accident probable.
        """
        weights = {'acc': 0.4, 'traj': 0.35, 'angle': 0.25}
        score = (weights['acc']   * acc_score
               + weights['traj']  * traj_score
               + weights['angle'] * angle_score)
        return score, score > 0.5
```

---

## Métriques de confiance par détection

Chaque détection retourne non seulement un label, mais un niveau de confiance
et un détail des scores par dimension — rendant les décisions explicables :

```
  Frame 1247 — Objet A (ID:3) vs Objet B (ID:7)
  ─────────────────────────────────────────────────
  Score accélération  : 0.82  ← décélération brutale détectée
  Score trajectoire   : 0.71  ← angle de collision direct
  Score angle change  : 0.45  ← déviation modérée
  ─────────────────────────────────────────────────
  Score composite     : 0.68  → ⚠️  ACCIDENT PROBABLE (conf: 68%)
```

---

## Lancer le système

```bash
git clone https://github.com/elouafi-abderrahmane-2002/car-crash-detection.git
cd car-crash-detection
pip install -r requirements.txt

# Télécharger les poids YOLOv3
wget https://pjreddie.com/media/files/yolov3.weights -O weights/yolov3.weights

# Lancer sur une vidéo
python detect.py --input videos/highway.mp4 --output results/

# Mode temps réel (webcam/stream)
python detect.py --input 0 --show
```

---

## Ce que j'ai appris

La vraie difficulté n'est pas la détection d'objets — YOLOv3 est robuste sur des
véhicules bien éclairés. Le problème est le tracking : quand deux véhicules se
chevauchent dans le champ de la caméra, le centroid tracker peut perdre leurs IDs
et les confondre, générant des faux positifs dans le calcul d'anomalie.

La solution était de conserver l'historique des 10 dernières positions et d'utiliser
une distance maximale autorisée entre deux positions consécutives — si un "saut" est
trop grand, on ne réassigne pas l'ID et on crée un nouvel objet. Ça a divisé les
faux positifs par ~3 sur les séquences de test.

---

*Projet réalisé dans le cadre de ma formation ingénieur — ENSET Mohammedia*
*Par **Abderrahmane Elouafi** · [LinkedIn](https://www.linkedin.com/in/abderrahmane-elouafi-43226736b/) · [Portfolio](https://my-first-porfolio-six.vercel.app/)*
