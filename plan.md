# Plan du projet Microduck Salto

## Objectif

Faire du salto avant la compétence principale du projet, d'abord avec une
assistance en simulation, puis sans plateforme ni vitesse initiale artificielle.
La chaîne commune doit rester la même pour toutes les compétences :

```text
configuration → tests CPU → smoke test → entraînement → évaluation → export ONNX → répétition CPU MuJoCo
```

À long terme, une nouvelle variante d'objectif, par exemple « courir le plus
vite possible », doit réutiliser cette chaîne et ne demander que l'ajout ou la
modification d'un petit profil de tâche.

## Hypothèses de départ

- Le premier objectif est un **salto avant**. Un salto arrière pourra réutiliser
  l'architecture, mais changera le signe de rotation et la stratégie de
  décollage.
- La plateforme est une aide d'apprentissage en simulation, pas une preuve que
  le mouvement sera sûr sur le robot réel.
- La hauteur de départ ne sera pas choisie définitivement avant les mesures de
  faisabilité physique.
- La policy conserve le contrat acteur 61D et les 14 actions actuelles.
- Le modèle `robot_allcollisions.xml`, les actionneurs BAM, les délais, le bruit
  capteur et l'export ONNX normalisé restent la référence sim2real.
- Les tâches existantes restent disponibles comme suite de non-régression.

## Définition d'une réussite

Un épisode est un salto réussi uniquement si les événements suivants arrivent
dans cet ordre :

1. les pieds sont en appui ;
2. les deux pieds quittent le support ;
3. le tronc effectue une rotation sagittale avant d'environ `2π` pendant la
   phase aérienne ;
4. aucun contact tête, tronc ou genou avec le sol ne survient avant les pieds ;
5. les pieds reprennent contact en premier ;
6. le robot revient debout et reste stable pendant une durée définie.

Chaque évaluation doit aussi publier : hauteur de départ, vitesse verticale au
décollage, moment/vitesse angulaire au décollage, durée de vol, rotation
aérienne, vitesse et accélération à l'impact, inclinaison finale et durée de
stabilisation. Un score total seul n'est pas une preuve de réussite.

## Principes de conception

- Ne pas transformer la roulade existante en salto. La roulade exige un support
  au sol pendant la rotation ; le salto exige une phase aérienne.
- Ne pas utiliser de trajectoire de keyframes ni de jackpot payé à chaque pas.
- Payer seulement l'augmentation du meilleur progrès de rotation déjà atteint,
  avec un débit plafonné.
- N'ouvrir les récompenses d'atterrissage qu'après une rotation aérienne valide.
- Introduire les taxes de mouvement et de douceur après la découverte du geste,
  sauf une protection légère contre les impacts extrêmes.
- Piloter la difficulté avec les réussites mesurées par type de spawn, pas
  uniquement avec le nombre global d'itérations.
- Mesurer les hypothèses physiques avant tout entraînement long.

## Feuille de route

### T0 — Établir la faisabilité physique

- [x] **T0.1 — Verrouiller l'état de référence**
  - Lancer la suite de tests CPU existante.
  - Vérifier le registre des tâches.
  - Noter le modèle, la masse, la tension BAM et les limites articulaires
    réellement chargés.
  - Livrable : résultat de référence reproductible avant les changements.
  - Validation : `uv run --with pytest pytest tests/` et `uv run list-envs`.

  **Résultat du 2026-08-31**

  - `uv run --with pytest pytest tests/` : **161 passed, 1 skipped** (162 tests
    collectés, 7,19 s).
  - `uv run list-envs` : **45 tâches** enregistrées ; `Mjlab-Roulade-Flat-MicroDuck`
    est présente.
  - Modèle effectivement compilé par la roulade :
    `robot_allcollisions.xml`, 16 corps, 15 joints dont le freejoint racine,
    14 actionneurs.
  - Masse totale MuJoCo : **0,73724318 kg**.
  - BAM chargé : moteur `xl330`, modèle `m6`, `kp_fw=200`, tension randomisée
    `6,5–8,2 V`, plancher `6,0 V`, délai `3–6` pas.
  - Limites articulaires principales : hanches yaw gauche `[-0,4363 ; 0,5236]`
    et droite `[-0,5236 ; 0,4363]` rad ; hanches roll `±0,384` rad ; hanches
    pitch, genoux et chevilles `±1,5708` rad ; `neck_pitch`
    `[-1,5708 ; 1,0472]` rad ; `head_pitch ±1,5708` rad ; `head_yaw ±2,9671`
    rad ; `head_roll ±0,4363` rad.
  - Les `ctrlrange` des actionneurs sont `[-10, 10]`; les limites ci-dessus sont
    les limites mécaniques MuJoCo à respecter dans le banc de décollage.

- [x] **T0.2 — Créer un banc de mesure du décollage**
  - Ajouter un script headless qui essaie des poses accroupies et des extensions
    symétriques sans PPO.
  - Mesurer `v_z`, l'apogée, le temps de vol, le moment angulaire sagittal, les
    saturations d'actionneur et les contacts.
  - Balayer plusieurs poses et cadences de commande sans dépasser les limites
    actuelles du modèle.
  - Livrable : rapport JSON/CSV et résumé lisible des meilleurs essais.
  - Validation : mesures finies, aucun NaN, résultats répétables avec une seed.

  **Résultat du 2026-08-31**

  - Script ajouté : `scripts/probe_salto_feasibility.py`.
  - Le banc utilise `ManagerBasedRlEnv` avec le modèle all-collisions et les
    actionneurs BAM de la roulade, mais sans PPO, récompenses, curriculum ni DR.
    Il exécute cinq profils ouverts en parallèle (`home_hold`, accroupissement
    50/75/100 % rapide et 75 % lent), avec mesure des appuis pieds, contacts
    tête/robot, décollage, atterrissage, rotation sagittale, hauteur, vitesses,
    moment angulaire, effort BAM et dépassement de limites articulaires.
  - Rapport nominal reproductible :

    ```bash
    uv run python scripts/probe_salto_feasibility.py --device cuda:0 \
      --repeats 2 --duration-s 2.5 --output artifacts/salto_feasibility.json
    ```

    Le smoke validé est la même commande avec `--repeats 1 --duration-s 0.8`.
  - Résultat nominal (10 essais) : appui initial **100 %**, NaN **0 %**,
    saturation BAM **0 %**, décollage **0 %**, atterrissage **0 %**. L'écart
    maximal sans contact des pieds est **0,06 s** et celui de tout le robot
    **0,04 s**, donc aucun essai ne satisfait le critère de trois pas aériens
    avec vitesse verticale positive.
  - Meilleure extension (`crouch_100_fast`) : `v_z` **0,247 m/s**, gain de
    hauteur **0,00090 m**, vitesse de tangage maximale **7,32 rad/s**, moment
    angulaire maximal **0,0355** (unité MuJoCo), effort actionneur maximal
    **0,641 Nm**, sans saturation ni dépassement de limite articulaire.
  - Le contact tête est finalement observé dans les 10 essais (et le contact
    robot reste actif) : la pose maintenue en boucle ouverte n'est pas un
    équilibre debout. Ce signal est conservé comme diagnostic de chute pour
    T0.3/T1.2, pas comme preuve de décollage.
  - Deux smoke tests avec la même seed donnent les mêmes taux et événements ;
    l'écart numérique GPU maximal observé sur les grandeurs continues est
    inférieur à `1,5e-3` (les événements et taux restent identiques, avec la
    variation flottante attendue de Warp CUDA).
  - Conclusion pour T0.3 : l'extension ouverte nominale ne produit pas encore
    de phase aérienne exploitable. Il faut mesurer une assistance (plateforme
    et/ou impulsion initiale) avant de définir le curriculum ; ces valeurs sont
    la baseline à battre, pas un lancement d'entraînement long.

- [x] **T0.3 — Décider du premier niveau d'assistance**
  - Calculer la combinaison minimale de hauteur de plateforme, vitesse verticale
    et vitesse angulaire initiale qui laisse une rotation physiquement possible.
  - Fixer les plages initiales à partir des mesures, pas d'une valeur arbitraire.
  - Critère de sortie : une configuration assistée permet une rotation et un
    atterrissage réalisables sans impact numériquement extrême.

  **Résultat du 2026-08-31**

  - Sonde ajoutée : `scripts/probe_salto_assistance.py`. Elle réutilise le même
    modèle all-collisions, BAM et capteurs que T0.2, sans PPO ni plateforme
    géométrique : `height_m` est la hauteur équivalente du plan des pieds au
    dessus du plan de réception. La pose initiale est le tuck mesuré, maintenu
    pendant le vol ; c'est donc une borne mécanique optimiste, pas encore une
    policy entraînée.
  - Critère `safe_assisted` : au moins `2π` de rotation sagittale intégrée
    avant le premier contact robot, contact pieds-d'abord, `|v_z| ≤ 2,0 m/s`
    au contact des pieds, aucune saturation BAM, aucun NaN et aucune violation
    de limite articulaire.
    Le seuil d'impact est un filtre de simulation configurable, pas une limite
    matérielle validée.
  - Balayage grossier reproductible :

    ```bash
    uv run python scripts/probe_salto_assistance.py --device cuda:0 \
      --repeats 1 --duration-s 1.0 --impact-vz-limit 2.0 \
      --output artifacts/salto_assistance.json
    ```

    Il couvre 495 cas (`height=0..1,0 m`, `v_z=-0,5..+0,5 m/s`,
    `ω_y=0..36 rad/s`). Résultat : aucun NaN ; 4,65 % atteignent rotation
    complète + pieds-d'abord et 3,23 % passent aussi le filtre d'impact.
  - Minimum de hauteur mesuré sur cette grille : **0,40 m**, avec
    `v_z=+0,50 m/s` et `ω_y=36 rad/s`. La solution sans vitesse verticale
    initiale retenue pour démarrer le curriculum est **0,80 m**, `v_z=0` et
    `ω_y=24 rad/s` : rotation **6,78 rad**, contact pieds-d'abord à **0,34 s**,
    `|v_z|=1,94 m/s`, sans NaN ni limite dépassée.
  - Un raffinement de 1 485 cas autour de la frontière (`0,30..0,95 m` par
    pas de 2,5 cm, `ω_y=16..36 rad/s` par pas de 2) est disponible dans
    `artifacts/salto_assistance_refined.json` (rejouable avec `--refined`).
    Quatre répétitions du candidat
    `0,80 m / 0 / 24 rad/s` reproduisent le même événement pieds-d'abord ; la
    frontière plus basse à `0,40 m` reste une assistance forte (`+0,50 m/s`,
    `36 rad/s`).
  - Décision T0.3 : commencer T1 avec une plateforme équivalente d'environ
    **0,80 m**, sans impulsion verticale artificielle, puis réduire la hauteur
    par paliers. La stabilisation debout après l'atterrissage et la conversion
    en vraie géométrie de plateforme restent à vérifier dans T1/T2.

### T1 — Construire l'environnement de plateforme

**État : T1.1, T1.2 et T1.3 livrés.**

- [x] **T1.1 — Ajouter un terrain de salto**
  - Créer une plateforme plane avec une zone de décollage et un sol de réception.
  - Prévoir plusieurs hauteurs configurables et une hauteur nulle.
  - S'assurer que les milliers d'environnements ont des géométries indépendantes
    et des origines correctes.

- [x] **T1.2 — Vérifier les poses initiales**
  - Tester debout et accroupi sur chaque hauteur prévue.
  - Maintenir chaque pose pendant 3 s avec bruit initial.
  - Mesurer la hauteur et surtout l'inclinaison du tronc.
  - Critère de sortie : aucune pénétration, aucun glissement injustifié, aucune
    chute due au reset ou à la géométrie.

- [x] **T1.3 — Créer la configuration `microduck_salto_env_cfg.py`**
  - Partir de la recette dynamique de la roulade pour la parité mécanique ; la
    logique aérienne du salto sera branchée par T2, après validation des poses.
  - Utiliser le modèle all-collisions et BAM.
  - Conserver exactement l'observation acteur 61D ; les commandes inutilisées
    restent présentes et reçoivent de petites plages non nulles.
  - Ajouter le garde NaN et `expand_bam_friction_fields`.

  **Résultat du 2026-08-31**

  - Terrain ajouté dans `src/mjlab_microduck/tasks/salto_terrain.py` : une boîte
    de décollage, un vide de `0,80 m`, puis un sol de réception. La difficulté
    interpole la hauteur `0..0,80 m` sur **9 niveaux** ; à hauteur nulle, le vide
    est supprimé et les deux surfaces forment un plan continu.
  - Configuration ajoutée dans `src/mjlab_microduck/tasks/microduck_salto_env_cfg.py`.
    Elle garde le modèle all-collisions, BAM, le contrat acteur **61D**, le bruit,
    le garde NaN et le reset roulade. `SALTO_PLATFORM_HEIGHT_M=0.4` permet de
    forcer une hauteur exacte au play ; l'entraînement démarre au niveau bas.
  - Le reset `set_roulade_state` accepte maintenant `add_env_origin=True` afin
    de placer les états debout/mid-roll au-dessus de la plateforme générée, au
    lieu d'écrire un z relatif au seul plan plat.
  - T1.2 est instrumentée par `scripts/probe_salto_platform.py` : maintien
    pendant 3 s de la pose de lancement (60 % vers le tuck) et de la pose
    accroupie (70 %), avec bruit articulaire `0,005 rad`, mesure de contact,
    inclinaison, dérive, limites et NaN. Le rapport reproductible est dans
    `artifacts/salto_platform_settle.json`.
  - La pose HOME a été rejetée pour ce reset : elle tombe avec le modèle BAM
    actuel. Un balayage 45–80 % a trouvé 60 % comme plus haute pose testée
    passant le seuil. La correction reste locale au salto : interpolation
    HOME→tuck à **60 %**, tronc à **0,083 m** au-dessus de la plateforme ;
    `HOME_FRAME` et les autres familles de politiques ne changent pas.
  - Résultat final : **10/10 stables**, contact initial des deux pieds
    **10/10**, aucun contact tête, aucun NaN ni dépassement de limite. La pose
    de lancement passe **5/5** (inclinaison max **20,17°**) et l'accroupi passe
    **5/5** (max **9,56°**) ; dérive maximale d'un pied **0,75 cm**.
  - Tâche enregistrée : `Mjlab-Salto-Platform-Flat-MicroDuck` et variante
    `Mjlab-Salto-Platform-Flat-Backlash-MicroDuck`. Le runner a un répertoire
    distinct `microduck_salto_platform_t1`. Le smoke test de 5 itérations passe ;
    les récompenses restent celles de la roulade uniquement pour vérifier la
    chaîne, et seront remplacées par l'automate aérien de T2.

### T2 — Implémenter l'état et les récompenses du salto

- [x] **T2.1 — Ajouter l'automate d'épisode dans `tasks/mdp.py`**
  - Latches : appui initial, décollage, en vol, rotation maximale, contact
    invalide, contact pieds, atterrissage stable.
  - Accumuler la rotation sagittale uniquement pendant la phase aérienne.
  - Ne jamais hardcoder les indices MuJoCo des servos.

  - Implémenté le 2026-08-31 dans `mdp.py` : l'automate par environnement expose
    les phases `READY → SUPPORT → AIRBORNE → CONTACT → STABLE` et la phase
    terminale `INVALID`.
  - Le décollage est le passage appui initial → absence de support ; la rotation
    positive autour de l'axe sagittal est intégrée seulement sans contact sol.
    Une garde par pas empêche les doubles intégrations quand plusieurs termes
    lisent l'état.
  - Le capteur `nonfoot_ground_contact` du salto sépare les contacts tête/tronc
    des pieds. La validation exige rotation complète, deux pieds, verticalité,
    vitesses linéaire et angulaire faibles pendant trois pas consécutifs.
  - Le hook `salto_state_machine` reste enregistré à poids nul au démarrage de
    T2.2 ; les latches sont remis à zéro par le reset salto. Les tests unitaires
    couvrent transitions, rotation au sol, contact invalide, garde anti-double
    appel et reset.

- [x] **T2.2 — Ajouter les signaux de tâche**
  - Progrès potentiel de rotation, payé une seule fois et plafonné en vitesse.
  - Amorçage du décollage actif seulement avant la perte d'appui.
  - Composite d'atterrissage : rotation valide × pieds d'abord × verticalité ×
    hauteur × pose.
  - Pénalité d'impact et amortissement d'arrivée, introduits progressivement.
  - Pénalités de dérive latérale et de rotation hors du plan sagittal.

  **Résultat du 2026-08-31**

  - Le signal `salto_rotation_progress` paie uniquement l'incrément de la
    meilleure rotation sagittale aérienne, avec un débit maximal de **5 rad/s**.
    Une rotation au sol, un contact déjà établi ou une rotation repassant en
    arrière ne peuvent donc pas créer un jackpot.
  - `salto_takeoff_bootstrap` utilise une frontière monotone de hauteur du
    tronc, active uniquement tant que l'appui initial est conservé. Le signal
    est fermé dès le décollage, initialise sa référence à la hauteur de spawn
    (aucun bonus constant) et ne récompense pas les oscillations répétées.
  - `salto_landing_composite` est un produit borné des facteurs rotation
    complète, pieds-d'abord, absence de contact invalide, verticalité, hauteur
    absolue au-dessus du sol de réception et pose de rentrée. Seule la hausse
    du meilleur score est payée ; la valeur de hauteur reste indépendante de
    l'origine de la tuile terrain.
  - `salto_impact_penalty` mesure l'accélération verticale entre les deux pas
    autour du premier contact et `salto_arrival_damping` taxe la vitesse
    angulaire résiduelle après un atterrissage valide. Leurs poids commencent à
    **0**, puis passent respectivement à `+0,002/+0,005` et
    `-0,025/-0,05` aux étapes **2500/3500 itérations**. Le signe positif de
    l'impact est volontaire : la fonction retourne déjà un coût négatif.
  - `salto_lateral_drift` et `salto_out_of_plane` sont des coûts bornés,
    actifs seulement en vol, avec poids négatifs. Les anciens termes
    `arrival_damping`, `gentle_landing` et `roulade_*` sont retirés de cette
    variante pour qu'aucun objectif de roulade ne reste actif par héritage.
  - Les états nécessaires (événements de décollage/atterrissage, vitesse
    verticale précédente et accélération mesurée) sont partagés par la garde
    anti-double-appel de l'automate. Les tests unitaires couvrent le plafond et
    la non-rémunération répétée, le composite monotone, la mesure d'impact et
    les signes de la pile T2.2.
  - Validation : smoke test `Mjlab-Salto-Platform-Flat-MicroDuck`, **64
    environnements × 5 itérations**, observation acteur **61D**, capteurs
    compilés et récompenses sans NaN ; le ciblé passe à **17/17** et la suite
    CPU complète à **178 passed, 1 skipped**.

- [x] **T2.3 — Écrire les tests de régression**
  - Signes des poids de récompense.
  - Une rotation au sol ne compte pas comme salto.
  - Un saut sans rotation ne valide pas le succès.
  - Un contact tête/tronc invalide l'atterrissage.
  - Une rotation complète suivie d'un atterrissage pieds d'abord ouvre la porte
    de stabilisation.
  - Les latches sont remis à zéro entre deux épisodes.
  - Le curriculum ne casse ni l'observation 61D ni les sélecteurs de joints.

  **Résultat du 2026-08-31**

  - Les tests dédiés sont regroupés dans `tests/test_salto_state_machine.py` et
    `tests/test_salto_platform_cfg.py` : transitions de l'automate, garde
    anti-double-appel, rotation strictement aérienne, saut sans rotation,
    contact tête/tronc invalide, reset, plafonnement des potentiels, impact et
    signes de la pile T2.2.
  - Un test de sélecteur simule des joints `passive_*` intercalés et vérifie que
    `_servo_joint_ids`/`_servo_joint_pos` ne gardent que les 14 servos. Un test
    de configuration vérifie aussi la parité des observations avec la roulade,
    le registre de tâches et les étapes de curriculum.
  - Validation ciblée : **19 passed**. Validation globale : **180 passed,
    1 skipped** avec `uv run --with pytest pytest tests/`.

### T3 — Mettre en place le curriculum

- [ ] **T3.1 — Apprendre la fin du mouvement**
  - Spawns en vol dans la seconde moitié de la rotation.
  - Le robot apprend ouverture, contact des pieds et stabilisation.

- [ ] **T3.2 — Apprendre la rotation assistée**
  - Spawns sur plateforme avec impulsion angulaire et/ou verticale mesurée.
  - Mélanger les angles et vitesses pour éviter une solution liée à un seul état.

- [ ] **T3.3 — Apprendre le décollage**
  - Réduire progressivement l'impulsion initiale artificielle.
  - Exiger que l'élan soit créé avant la perte de contact des pieds.

- [ ] **T3.4 — Réduire la hauteur de la plateforme**
  - Promouvoir un environnement vers une plateforme plus basse après plusieurs
    réussites.
  - Le rétrograder après plusieurs échecs afin de maintenir des données utiles.
  - Garder simultanément plusieurs niveaux pour éviter l'oubli des phases.

- [ ] **T3.5 — Atteindre le sol plat**
  - Supprimer la plateforme et toutes les impulsions artificielles.
  - Ne passer à cette étape que si les métriques de décollage mesurées en T0
    rendent le salto au sol physiquement plausible.

### T4 — Intégrer la tâche dans la pipeline

- [x] **T4.1 — Enregistrer la tâche**
  - Ajouter `Mjlab-Salto-Platform-Flat-MicroDuck` dans `tasks/__init__.py`.
  - Utiliser un `experiment_name` distinct.
  - Ajouter la variante backlash avec le même modèle all-collisions ; sa
    validation dynamique complète reste après T2.

- [ ] **T4.2 — Ajouter la compétence au playground**
  - Ajouter `[salto]` à `configs/skills.toml` avec budget et nom ONNX propres.
  - Permettre `train`, `export`, `validate`, `demo` et `pipeline` pour une
    compétence quelconque, pas seulement `walking` ou la mission complète.

- [ ] **T4.3 — Créer l'évaluateur headless du salto**
  - Produire un rapport par bucket de hauteur et d'assistance.
  - Séparer les taux de décollage, rotation, pieds-d'abord et stabilité finale.
  - Enregistrer quelques rollouts représentatifs, y compris les échecs.

- [ ] **T4.4 — Ajouter l'inférence ONNX**
  - Exporter avec `scripts/export.py` afin de conserver le normaliseur.
  - Ajouter le déclenchement du salto à la répétition CPU MuJoCo.
  - Vérifier que le bloc de commande 13D envoyé au runtime est correct.

### T5 — Boucle d'entraînement

- [x] **T5.1 — Smoke test obligatoire**
  - Commande validée :
    `uv run train Mjlab-Salto-Platform-Flat-MicroDuck --env.scene.num-envs 64 --agent.max_iterations 5`.
  - Vérifier : construction, 61D, pas de NaN, calcul de chaque récompense et
    export ONNX.

- [ ] **T5.2 — Premier run assisté**
  - Entraîner seulement les étapes fin de rotation et atterrissage.
  - Inspecter les vidéos et les métriques par type de spawn avant de modifier les
    récompenses.

- [ ] **T5.3 — Étendre le curriculum par preuves**
  - N'introduire décollage, baisse de hauteur et régularisation qu'après
    consolidation de l'étape précédente.
  - À chaque frontière de curriculum, vérifier qu'aucune métrique apprise ne
    chute durablement.

- [ ] **T5.4 — Run robuste**
  - Réactiver progressivement la DR sim2real complète.
  - Évaluer plusieurs seeds et le modèle backlash.
  - Ne pas annoncer « réussi » sur le seul reward total.

### T6 — Généraliser les objectifs sans réécrire la pipeline

- [ ] **T6.1 — Définir un petit schéma de profil**
  - Champs minimaux : famille de tâche, `task_id`, budget, export, évaluateur,
    seuils de réussite et quelques overrides explicitement supportés.
  - Garder les fonctions physiques complexes en Python ; ne pas inventer un DSL
    générique de récompenses.

- [ ] **T6.2 — Débrancher la validation de la mission fixe**
  - Associer chaque profil à son évaluateur.
  - Faire en sorte que la pipeline sélectionne l'évaluateur depuis la
    configuration.

- [ ] **T6.3 — Valider l'architecture avec un profil `sprint`**
  - Réutiliser la famille Velocity.
  - Modifier seulement les plages de vitesse, les poids autorisés et les critères
    d'évaluation dans le profil.
  - Critère de sortie : entraînement, export et évaluation fonctionnent sans
    nouvelle branche spéciale dans la CLI.

### T7 — Préparer le sim2real du salto

- [ ] Répéter la policy exportée dans `scripts/infer_policy.py`.
- [ ] Mesurer la sensibilité à la tension, au backlash, aux délais, au frottement,
  aux masses et à l'IMU.
- [ ] Fixer des limites acceptables d'impact et de saturation avant le matériel.
- [ ] Préparer un protocole matériel avec portique/longe, réception souple, arrêt
  d'urgence et progression indépendante de la plateforme simulée.
- [ ] Ne tester sans assistance que lorsque les essais attachés sont répétables et
  que l'utilisateur valide le niveau de risque.

## Ordre de travail immédiat

```text
T0.1 état de référence
  → T0.2 banc de décollage
  → T0.3 paramètres d'assistance
  → T1 plateforme et resets
  → T2 automate et récompenses
  → tests + smoke test
  → premier run assisté
```

La généralisation complète des profils (`T6`) vient après le premier smoke test
du salto. Cela permet de découvrir les paramètres réellement communs avant de
figer une abstraction.
