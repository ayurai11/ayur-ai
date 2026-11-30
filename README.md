# AyurAI: Trace the Granthas

A student prototype that searches a small collection of classical Ayurveda references for five herbs
(Ashwagandha, Guduchi, Haritaki, Amalaki, Pippali), with AyurParam for plain-language help.

**Study and research only. Not for diagnosis, treatment or dosage.**

## How it works

1. A herb name or synonym is matched against `data.csv` by keywords.
2. References, shlokas and properties are printed from those records only.
3. Main passages are shown first; other books open in pop-ups.
4. "Compare" shows one row per book and flags differences in Virya or Vipaka.
5. AyurParam explains only entries that a person has marked as checked. It may also suggest a stored
   herb when a question names none.
6. If nothing matches, the app says "No evidence found".

## Current limits

- Entries are source linked; **expert review is pending**.
- Search is keyword based. Conditions, formulations and research papers are future scope.
- The filter on AI text is basic, and AI text can still be wrong.
- Rasa, Guna, Virya, Vipaka and the plain-language notes were prepared with AI help.
- Botanical names and families need confirmation.

## Data in this repository

- **Charaka Samhita, Sutrasthana 4:** Sanskrit lines from
  [Charak Samhita Online](https://www.carakasamhitaonline.com/index.php/Shadvirechanashatashritiya_Adhyaya),
  reported as CC BY-NC-SA 4.0 unless otherwise noted. This licence applies to that material, not to
  the code.
- **Nighantu entries:** verse references and notes based on the
  [NIIMH e-Nighantu](https://niimh.nic.in/ebooks/e-Nighantu/). Their Sanskrit text is **not
  redistributed here**, as the site states all rights reserved (CCRAS). The demonstration app shows
  those shlokas; this repository does not.
- **Safety notes** summarise PubMed abstracts and are not classical statements.

## Run it (Google Colab)

You need a Hugging Face account that has accepted the
[AyurParam](https://huggingface.co/bharatgenai/AyurParam) access form, and its access token.

1. Upload `AYUR_AI_ONE_CLICK.ipynb` to Google Colab and select a T4 GPU runtime.
2. Add a Colab secret named `HF_TOKEN` and allow notebook access.
3. Choose Runtime, then Run all.
4. Open the `gradio.live` link. It works only while the notebook is running.

## Licence

Code: Apache 2.0. AyurParam, the logo and the source texts keep their own rights and licences.

Prepared with AI assistance.
