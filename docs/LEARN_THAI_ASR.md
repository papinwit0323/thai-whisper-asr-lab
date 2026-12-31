# คู่มือเรียนรู้เจาะลึก: Fine-tune `Whisper-large-v3-turbo` สำหรับภาษาไทย

เอกสารนี้สรุป **ความรู้ด้าน Speech / Audio AI** เบื้องหลังโค้ดทั้งหมดใน `thai-whisper-asr-lab` เพื่อให้เอาไปต่อยอดทำงานจริง (ถอดเสียงประชุม, Call center, ศัพท์เฉพาะองค์กร) และใช้ตอบสัมภาษณ์ตำแหน่ง AI / ML Engineer ได้ชัดเจน

---

## 1. ทำไมเลือก `openai/whisper-large-v3-turbo`?

| รุ่น | Encoder Layers | Decoder Layers | พารามิเตอร์ | จุดเด่น |
| --- | --- | --- | --- | --- |
| `whisper-large-v3` | 32 | 32 | ~1.55B | แม่นสูงสุด แต่ decode ช้ากว่าและกิน VRAM เยอะ |
| **`whisper-large-v3-turbo`** | **32 (เหมือนเดิม!)** | **4 (ตัดลง 8 เท่า!)** | **~809M** | **เร็วกว่า ~4–8× ความแม่นใกล้เคียงเดิมมาก เทรนบน L4 24GB ได้ลื่น** |

เหตุผลที่สถาปัตยกรรมนี้ฉลาดมาก: การทำงานของ ASR ฝั่ง **Encoder** (แปลงคลื่นเสียงเป็น representation) ทำแบบขนานทั้ง 30 วินาทีได้ครั้งเดียว ส่วนฝั่ง **Decoder** ต้องทำงานทีละ token (autoregressive) → การตัด decoder จาก 32 เหลือ 4 ชั้นจึงเร่งความเร็วได้มหาศาลโดยแทบไม่เสียความสามารถในการฟัง!

---

## 2. เสียง → Log-Mel Spectrogram (`16kHz`, `<= 30s`)

Whisper ไม่ได้รับ raw waveform เข้าตรง ๆ:
1. Resample เสียงเป็น **16,000 Hz** (mono)
2. ตัดหรือ pad ความยาวไม่เกิน **30 วินาที** (`max_duration_sec: 30.0` ใน `config.py`)
3. แปลงเป็น **128-bin Log-Mel Spectrogram** (`input_features` ขนาด `(128, 3000)`) — เปรียบเสมือน "ภาพของความถี่เสียงตามเวลา"

---

## 3. SpecAugment — ทำไมต้องเปิดตอน fine-tune dataset ขนาด ~3k ประโยค?

ดูที่ `src/thai_whisper_asr/train.py`:
- เมื่อ dataset เล็ก (อย่าง `google/fleurs` ไทย ~2,800 ประโยค) โมเดลอาจ **จำเสียงผู้พูด/background noise** แทนที่จะเรียนรู้การถอดเสียงทั่วไป
- **SpecAugment** สุ่มปิด (mask) บางช่วงเวลา (`mask_time_prob=0.05`) และบางแถบความถี่ (`mask_feature_prob=0.04`) ใน Log-Mel Spectrogram คล้ายกับ Cutout ในงานภาพ → บังคับให้โมเดลฟังบริบทรอบข้างแทนการท่องจำ

---

## 4. LoRA vs Full Fine-tuning (ทำไม `whisper_th_lora.yaml` ถึงเป็น default?)

- **LoRA (`r=32`, `alpha=64`, `q_proj/k_proj/v_proj/out_proj`):**
  - เทรนแค่ ~1–2% ของพารามิเตอร์ทั้งหมด
  - กัน **catastrophic forgetting** (ไม่ลืมภาษาอังกฤษ/ศัพท์เทคนิคที่ Whisper รู้ดีอยู่แล้ว!)
  - ใช้ `learning_rate=1e-4` (สูงกว่า Full FT ~10 เท่าเพราะอัปเดตเฉพาะเมทริกซ์ LoRA)
  - ไฟล์ผลลัพธ์เล็กมาก (~100 MB) อัปโหลดขึ้น Hugging Face แป๊บเดียว
- **Full FT (`configs/whisper_th_full.yaml`):**
  - ใช้ `learning_rate=1e-5`
  - เหมาะเทียบเป็น ablation บน A100 หรือเมื่อมี dataset ภาษาไทยใหญ่หลักหมื่น–แสนประโยค

---

## 5. กับดักเฉพาะของภาษาไทย: CER vs WER & Unicode Normalization

ดูที่ `src/thai_whisper_asr/text_norm.py` — นี่คือจุดที่ **ทำให้พอร์ตดูเป็นวิศวกรที่ทำงานภาษาไทยจริง ๆ**:

1. **ภาษาไทยไม่มีเว้นวรรคระหว่างคำ!**
   - ถ้าใช้ space-split WER ธรรมดา ประโยคที่ผิดแค่ 1 ตัวอักษรจะโดนคิด **WER = 100%** ทันที
   - เราจึงใช้ **CER (Character Error Rate)** เป็นตัวชี้วัดหลัก (ตัดเว้นวรรคทิ้ง เทียบระยะ Levenshtein ระดับตัวอักษร)
   - และเมื่อวัด **WER** เราใช้ **`pythainlp` (`engine="newmm"`)** ตัดคำไทยก่อนเสมอ!
2. **กับดัก Unicode ภาษาไทยที่ตาเปล่ามองไม่ออก:**
   - **`เเ` (`\u0e40\u0e40`) vs `แ` (`\u0e41`):** หน้าตาเหมือนกันเป๊ะ แต่คนละ codepoint → ถ้าไม่ normalize โมเดลที่ถอดถูกจะโดนหักคะแนนฟรี!
   - **`ํ + า` vs `ำ` (`\u0e33`):** จับรวมเป็นสระอำมาตรฐานตัวเดียว
   - **Zero-width characters (`\u200b`, `\ufeff`):** ลบทิ้งก่อนคำนวณ edit distance

---

## 6. Real-Time Factor (RTF) คืออะไร?

ใน `src/thai_whisper_asr/eval.py`:
$$\text{RTF} = \frac{\text{เวลาที่ใช้ถอดเสียง (วินาที)}}{\text{ความยาวไฟล์เสียงจริง (วินาที)}}$$
- **`RTF = 0.05`** แปลว่าถอดเสียง 100 วินาทีเสร็จภายใน **5 วินาที** (**เร็วกว่าเวลาจริง 20×**)
- เป็นตัวเลขที่สาย Production / Voice Agent / Call Center ถามเสมอควบคู่กับ CER!

---

## 7. จุดพลาดบ่อยใน `transformers` รุ่นใหม่

- **`forced_decoder_ids`:** เลิกใช้แล้วใน `transformers` รุ่นใหม่ → ต้องเคลียร์เป็น `None` แล้วตั้งบน `model.generation_config.language = "th"`, `task = "transcribe"` แทน
- **`labels = -100`:** ใน `make_speech_seq2seq_collator` ต้องแทนที่ pad token ใน label ด้วย `-100` เพื่อให้ CrossEntropyLoss ไม่คำนวณ loss บน padding
- **BOS token ซ้ำ:** ถ้า tokenizer เติม `bos_token_id` ข้างหน้า `labels` ต้องตัดออก 1 ตัว เพราะ Whisper เติมให้อัตโนมัติตอน `generate()`
- **`eval_strategy` vs `evaluation_strategy`:** `build_seq2seq_kwargs` เช็ก signature อัตโนมัติให้รันได้ทั้ง `transformers` 4.x และ 5.x

---

## 8. คำถามสัมภาษณ์สาย Speech / Audio AI ที่ตอบได้จากโปรเจกต์นี้

1. *ทำไมใช้ CER เป็นหลักแทน WER สำหรับภาษาไทย?* → ไม่มี word boundary; WER ขึ้นกับคุณภาพ word tokenizer (`newmm`/DeepCut)
2. *ทำไม `whisper-large-v3-turbo` ถึงเร็วกว่า `large-v3` มาก?* → คง encoder 32 ชั้นไว้ แต่ลด decoder เหลือ 4 ชั้น (autoregressive bottleneck)
3. *เจอปัญหา Catastrophic Forgetting หรือ Overfitting บน dataset เล็กแก้ยังไง?* → LoRA + SpecAugment + lower LR + เลือก checkpoint ด้วย `eval_cer` (`load_best_model_at_end=True`)
4. *ทำไมก่อนคิด CER/WER ภาษาไทยต้อง normalize Unicode?* → กัน false error จาก `เเ` vs `แ`, `ํา` vs `ำ`, zero-width space, และวรรคตอน
