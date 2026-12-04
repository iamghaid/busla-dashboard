# بوصلة | Busla

لوحة إنذار مبكر بخسائر فئات تأمين المركبات قبل التجديد، مع توصيات بأثرها المالي. نموذج أولي لبرمجان التأمين (المسار 02: الذكاء الاصطناعي والبيانات).

An early-warning dashboard for motor insurance segment losses before renewal, with recommendations and their financial impact. Hackathon prototype.

- `index.html`: the dashboard (single file, works offline, Arabic/English, light/dark).
- `model/`: the model code (LightGBM frequency × severity) and its results.
- `data/`: the segment-level results the dashboard draws.

Data: freMTPL2 (677,991 real French motor policies) via [CASdatasets](https://github.com/dutangc/CASdatasets). Current prices are assumed (the data has none); currency EUR. It demonstrates the method, not Saudi market figures.
