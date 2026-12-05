# BattleBench Fluid 3v3 — Body & Brain Design-Space Report

> [!IMPORTANT]
> **Headline Result (100 Strictly Unseen Matches, 100% Fair Rules):**
> Our co-evolved Generation-3 squad (**Moray · Corsair · Trident**) paired with a newly discovered **992-parameter Compact Optic-Tectum brain** decisively defeated our frozen original organisms **43 wins – 50 draws – 7 losses** across 100 unseen side-swapped matches — a **6.1-to-1 win-to-loss ratio**, **44 goals scored to 7 conceded (6.3× goal ratio)**, and an **86.0% win rate in decisive games**.
> Every single body and brain obeys the exact same fluid drag, mass, fuel burn, part count, motor torque, bounce limits, and limited local vision as the original baseline — **zero free lunches and zero hardcoded tactics**.

---

## 1. Exploring the Body Design Space (19 Fair Species)

We designed, trained, and tested **19 distinct underwater species** across three evolutionary generations — from pure swimmers to armored grapplers, broad hydrofoils, oar-scullers, and supersonic whip-eels.

| Generation | Species | Parts | Top Sustained Speed | Nutrients / Run | Swimming Score | Body Concept |
|---|---|---:|---:|---:|---:|---|
| Original v2 | **Serpent** | 25 | 148.0 px/s | 6.00 | 192.3 | Unarmed undulating eel |
| Original v2 | **Flatworm** | 27 | 91.7 px/s | 1.33 | 38.4 | Undulating ribbon (chassis for old Specialists) |
| Original v2 | **Paramecium** | 33 | 65.9 px/s | 2.50 | 63.0 | 16-pair cilia rower |
| Original v2 | **Jellyfish** | 29 | 58.3 px/s | 3.33 | 99.0 | Pulsing bell swimmer |
| Gen 1 | **Trident** *(Champion Squad)* | 24 | **95.4 px/s** | **3.50** | **94.8** | 4-pair folding oars + twin trapping prongs + springy central ram |
| Gen 1 | **Manta / Hammerhead / Squid** | 22–26 | 32–46 px/s | 2.17–2.67 | 61–77 | Wide wings, broad hammers, trailing tentacles |
| Gen 2 | **Kraken & Barracuda** | 27 | 50.7–54.3 px/s | 2.83 | 82.7–84.4 | Heavy front weapons on wide sideways fins |
| Gen 3 | **Mako** | 29 | 62.3 px/s | 1.67 | 49.9 | Eel spine with heavy front hammer rods *(proved the head-recoil law)* |
| Gen 3 | **Corsair** *(Champion Squad)* | 24 | **104.5 px/s** | **4.17** | **115.4** | High-torque slim folding oars + twin swept springy javelins + ram |
| Gen 3 | **Moray** *(Champion Squad)* | 25 | **168.1 px/s** | **9.67** | **327.1** | **All-time record:** clean springy bullet nose + high-torque eel spine + 3-segment whip-stinger tail |

### Three Hydrodynamic Laws We Discovered
1. **Sideways Wings Act Like Parachutes:** Fluid drag pushing perpendicular to a limb is 31× stronger than drag sliding along it. Wide umbrella wings and broad side fins (*Kraken*, *Barracuda*, *Manta*) capped out around **50–54 px/s**, whereas slim undulating spines and folding two-joint rowing oars sliced cleanly past **100+ px/s**.
2. **The Head-Recoil Biomechanics Law:** Bolting heavy front pincers or spears onto an eel's nose (*Mako*) damps the rhythmic head sway that launches its swimming wave, cutting speed by more than half. Keeping the nose clean with a compact springy bullet head and shifting the weapon to a 3-segment springy whip-stinger tail vaulted **Moray** to **168.1 px/s** and **9.67 nutrients/run** — beating even our unarmed original Serpent by **70% in swimming return** while carrying heavy striking armor.
3. **Oar-Scullers Carry Heavy Front Weapons for Free:** Unlike eels, rowing creatures don't need head sway to generate thrust. Pairing four slim folding two-joint oars with twin swept springy javelins and a central ram gave **Corsair** (**104.5 px/s**) and **Trident** (**95.4 px/s**) crisp turning and front-mounted striking power without sacrificing speed.

---

## 2. Exploring the Brain Design Space (7 Architectures)

All seven team-brain architectures receive the exact same limited-vision local sensory stream and run natively in the browser with verified parity:

1. **Flat Recurrent Baseline (Original v2):** One shared memory network mapping raw sensors directly to continuous steering, throttle, limb actuation, and lights. Learns cautious midfield play, but burns through fuel (`17%+` limp-home on fast bodies) and rarely finishes shots.
2. **Role-Split Recurrent Brain:** Gives each of the three squad slots its own dedicated decision head so striker, sweeper, and defender can diverge.
3. **Entity-Attention Recurrent Brain:** Separates nearby orb, teammates, opponents, and fuel pads into distinct tokens before attending over them.
4. **Dual-Stream Reflex + Strategic Brain:** Splits fast tactile collision reflexes from slower strategic memory.
5. **Continuous Optic-Tectum Brain:** Scores local candidate directions (orb, shooting line, fuel pad, defense, teammates, opponents) using smooth attention weights. *Key discovery:* under noisy exploration, smooth softmax weights average opposing directions together and cancel out near zero.
6. **Hybrid Discrete-Target Optic-Tectum Brain (~48,000 parameters):** Replaced smooth averaging with a crisp discrete choice over 10 strictly local limited-vision directions while keeping continuous control over throttle, limbs, and lights. Immediately broke the stalemate and hit **80% validation win rate**, but its large parameter count made long-horizon evolutionary search noisy and prone to overfitting small seed sets.
7. **Compact Optic-Tectum Brain (992 parameters — Overall Champion):** Compressed the discrete optic-tectum design down by **50×** into a razor-lean 14-feature local sensory summary, an 8-unit recurrent memory core, learned per-role biases, and a direct tactile reflex skip. With only **992 total parameters**, full-match evolutionary search gained a massive signal-to-noise boost, eliminated overfitting, and generalized cleanly to 100 unseen matches.

---

## 3. Official 100-Match Unseen-Seed Championship Gauntlet

Every match below was played on **strictly unseen random seeds**, **side-swapped** (equal games as Blue and Red), against our **frozen original v2 brain** across three different opponent lineups:

| Matchup (Unseen Seeds) | Games | Goals For – Against | Goal Ratio | Record (W–D–L) | Overall Win Rate | Decisive-Game Win Rate | Limp-Home Fuel % | Light–Fuel Correlation |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Gen-3 Champions** vs Original Specialists *(Thresher · Mantis · Bulwark)* | 40 | **0.47 – 0.10** | **4.7×** | **18W – 18D – 4L** | **67.5%** | **81.8%** | **5.2%** | **−0.58** |
| **Gen-3 Champions** vs Original Pure Swimmers *(Serpent · Paramecium · Jellyfish)* | 40 | **0.45 – 0.05** | **9.0×** | **18W – 20D – 2L** | **70.0%** | **90.0%** | **5.9%** | **−0.67** |
| **Gen-3 Champions** vs Mixed Original *(Serpent · Mantis · Bulwark)* | 20 | **0.35 – 0.05** | **7.0×** | **7W – 12D – 1L** | **65.0%** | **87.5%** | **5.1%** | **−0.63** |
| **Combined 100-Match Gauntlet Total** | **100** | **44 – 7 total** | **6.3×** | **43W – 50D – 7L** | **68.0%** | **86.0%** | **5.5%** | **−0.63 avg** |
| *Bonus: Turbo Striker Squad (Moray · Moray · Corsair)* vs Original Specialists | 20 | **0.50 – 0.05** | **10.0×** | **10W – 9D – 1L** | **72.5%** | **90.9%** | **4.4%** | **−0.59** |

---

## 4. 2×2 Factor Ablation: Proving True Body × Brain Co-Evolution

To verify whether our wins came from the new bodies alone, the new brain alone, or true synergy between both, we ran a controlled **2×2 unseen-seed ablation** against the original Specialists:

| Squad Bodies | Brain Architecture | Goals For – Against | Record (W–D–L) | Overall Win Rate | Limp-Home Fuel % | Light–Fuel Correlation |
|---|---|---:|---:|---:|---:|---:|
| Original Specialists | Original Baseline Brain | 0.05 – 0.05 | 50% mirror | 50.0% | ~15% | +0.12 *(unstructured)* |
| Original Specialists | **New Compact Optic-Tectum Brain** | 0.05 – 0.05 | 1W – 18D – 1L | 50.0% | **6.5%** | **−0.56** *(emergent beacon!)* |
| **New Gen-3 Bodies** | Original Baseline Brain | 0.00 – 0.10 | 0W – 18D – 2L | 45.0% | 17.3% | +0.12 *(unstructured)* |
| **New Gen-3 Bodies** | **New Compact Optic-Tectum Brain** | **0.47 – 0.10** | **18W – 18D – 4L** | **67.5% (81.8% dec.)** | **5.2%** | **−0.58** *(emergent beacon!)* |

> [!TIP]
> **Why Both Were Required:**
> - **New bodies with the old brain scored zero goals in 20 games (0W–18D–2L)** — the sluggish original brain burned through fuel (`17.3%` limp-home) and overshot the ball with supersonic bodies.
> - **Old bodies with the new brain immediately slashed fuel exhaustion in half (`6.5%`) and flashed distress lights (`r = −0.56`)**, but lacked the top speed and strike impulse to punch goals past defenders.
> - **Putting both together created a superlinear leap** — cutting fuel exhaustion to `5.2%` while multiplying goal scoring nearly **10×**!

---

## 5. Emergent Bioluminescence: Spontaneous Low-Fuel Distress Beacons

We never gave creatures any reward, penalty, or hardcoded meaning for their bioluminescent lights — the lighting channels were completely free outputs. Yet across every single matchup (and even when transplanted onto the old Specialist bodies!), our evolved Compact Optic-Tectum brain spontaneously converged on a **strong negative correlation between light intensity and remaining fuel (`r = −0.56 to −0.67`)**:
- When swimming at healthy energy, creatures glow cool cyan/green while pressing the orb.
- As energy drops toward limp-home territory, their rings shift into **bright amber/orange distress halos** visible across the whole dish, right as they peel off toward golden nutrient pads to recharge.

---

## 6. Visual Match Verification

Below is a 16-frame live capture straight from the standalone browser arena (**Blue Gen-3 Champions: Moray · Corsair · Trident** vs **Red Original Pure Swimmers: Serpent · Paramecium · Jellyfish**):
- **0.3s – 4.9s:** Blue's **Moray** wins the sprint to center dish ahead of Red's Serpent while **Corsair** and **Trident** sweep into midfield formation.
- **7.2s – 27.9s:** Blue physically pins Red into the lower-right corner, banking the orb along the wall with active strikes and maintaining **41% team fuel** vs Red's **27%**.
- **30.2s – 32.5s:** **Moray** flashes a bright blue beacon as it wraps cleanly around the corner and punches the orb straight into Red's net (**BLUE GOAL! 1–0**).

![Gen-3 Champions vs Original Swimmers — 16-Frame Browser QA Strip](docs/qa_champ_vs_swim.png)

---

## 7. Scaling Further Overnight on Google Colab

For even longer overnight runs on your Google AI Ultra / Colab Pro+ compute (L4 or A100 High-RAM with Background Execution), we also prepared a ready-to-run **Colab Overnight Evolution Notebook** in the repository. It clones the branch, compiles both multi-core Rust physics engines across all Colab CPU cores, continues large-population evolution directly from our winning 992-parameter champion brain, runs the full 100-match unseen-seed gauntlet plus 2×2 ablation, and rebuilds the playable arena automatically.

