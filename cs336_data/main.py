import os
import pathlib
from tqdm import tqdm
import re

from tests.adapters import run_extract_text_from_html_bytes
from tests.adapters import run_identify_language
from tests.adapters import run_mask_emails, run_mask_ips, run_mask_phone_numbers
from tests.adapters import run_classify_nsfw,run_classify_toxic_speech
from tests.adapters import run_gopher_quality_filter

DATA_PATH = (pathlib.Path(__file__).resolve().parent.parent) / "cs336_data"
HTML_FOLDER = os.path.join(DATA_PATH, "downloaded_pages")
QUALITY_MODEL_PATH = os.path.join(DATA_PATH, 'quality_classifier.ftz')

from fastwarc.warc import ArchiveIterator, WarcRecordType

def test_extract_text_from_warc_file():
    filepath = "/home/wang/cs336-assignments-new/assignment4-data/data/CC/example.warc.gz"
    outpath = os.path.join(DATA_PATH, "warc_extracted.txt")

    max_pages = 20
    count = 0

    with open(filepath, "rb") as f, open(outpath, "w", encoding="utf-8") as out:
        for record in ArchiveIterator(f):
            if record.record_type != WarcRecordType.response:
                continue

            html_bytes = record.reader.read()
            if not html_bytes:
                continue

            text = run_extract_text_from_html_bytes(html_bytes)
            if not text:
                continue

            # -------- 关键改动 1：压缩连续空行 --------
            # 将多个连续换行压缩为最多 1 个空行
            text = re.sub(r"\n\s*\n+", "\n\n", text).strip()

            if len(text) < 200:   # 可选：过滤过短页面（导航页/错误页）
                continue

            # -------- 关键改动 2：每个网页加分隔 --------
            out.write(f"\n\n========== PAGE {count + 1} ==========\n\n")
            out.write(text)
            out.write("\n")

            count += 1
            if count >= max_pages:
                break

    assert count > 0, "没有成功抽取到任何网页正文"
    print(f"已成功抽取 {count} 个网页，写入 {outpath}")


def test_identify_language():
    with open(os.path.join(DATA_PATH, "warc_extracted.txt"), "r") as f:
        lines = f.readlines()

    for text in lines:
        predicted_language, score = run_identify_language(text)
        print(f"Predicted language: {predicted_language}, Score: {score}")


def test_mask_pii_from_warc():
    import random
    filepath = os.path.join(DATA_PATH, "warc_extracted.txt")
    with open(filepath, "r") as f:
        text = f.read()

    sample_lines = text.splitlines()   # ✅ 按行拆分

    for mask_pii in [run_mask_emails, run_mask_ips, run_mask_phone_numbers]:
        n_replacements = 0
        for idx, line in enumerate(sample_lines):
            masked, masked_cnt = mask_pii(line)
            if masked != line:
                n_replacements += 1
                print(f"Example #{n_replacements}")
                print(f"Original: {line}")
                print(f"Masked  : {masked}\n")

        print(f"Total replacements made: {n_replacements} out of {len(sample_lines)} samples")


def test_nsfw_from_warc():
    filepath = os.path.join(DATA_PATH, "warc_extracted.txt")
    with open(filepath, "r") as f:
        text = f.read()

    sample_lines = text.splitlines()   # ✅ 按行拆分

    
    for idx, line in enumerate(sample_lines):
        labels,confidence = run_classify_nsfw(line)
        print(f"Example #{idx+1}, {line}")
        print(f"Labels: {labels}, Confidence: {confidence}\n")

        label, score = run_classify_toxic_speech(line)
        print(f"Example #{idx+1}, {line}")
        print(f"Label: {label}, Score: {score}\n")
    

def run_text_preprocess(text: str) -> str | None:
    """
    1. run_gopher_quality_filter
    2. mask_pii
    """
    if not run_gopher_quality_filter(text):
        return None

    n_replacements = 0
    text = text.replace('\n', ' ')

    masked_cnt_total = 0
    masked = text
    # 依次应用三个mask
    for mask_pii in [run_mask_emails, run_mask_ips, run_mask_phone_numbers]:
        masked, masked_cnt = mask_pii(masked)
        masked_cnt_total += masked_cnt
    
    # 输出仅当有替换发生时
    if masked != text:
        n_replacements += 1

    return masked




import os
from tqdm import tqdm
from fastwarc.warc import ArchiveIterator, WarcRecordType


def test_form_dataset_quality_classifier():
    """
    处理、保存一体化，防止内存溢出
    正样本：subsampled_positive_urls.warc 里的网页（label=wiki）
    负样本：example.warc.gz 里的网页（label=cc）
    """

    # ========== 路径配置 ==========
    pos_warc_path = "/home/wang/cs336-assignments-new/assignment4-data/cs336_data/subsampled_positive_urls.warc"
    neg_warc_gz_path = "/home/wang/cs336-assignments-new/assignment4-data/data/CC/example.warc.gz"
    train_path = os.path.join(DATA_PATH, "train.txt")

    # 可选：每类最多取多少条（防止训练集无限大）
    MAX_POS = 100  # 你原来取 5000 个 html，这里保持同等规模
    # 负样本数量将对齐正样本数量（balanced）

    # 可选：每条文本最少长度，过滤掉太短的噪声
    MIN_CHARS = 100000

    # ========== 先清空旧的 train.txt（避免重复 append） ==========
    # 如果你希望每次运行都重新生成训练集，建议清空
    # 如果你希望累积追加，就注释掉这一段
    with open(train_path, "w", encoding="utf-8") as out:
        pass

    # ========== 正样本：从 WARC 逐条抽取 ==========
    num_examples_pos = 0
    with open(pos_warc_path, "rb") as f:
        for record in tqdm(ArchiveIterator(f), desc="Processing positive WARC", unit="rec"):
            if record.record_type != WarcRecordType.response:
                continue

            html_bytes = record.reader.read()
            if not html_bytes:
                continue

            text = run_extract_text_from_html_bytes(html_bytes)
            if not text:
                continue

            text = run_text_preprocess(text)
            if not text :
                continue

            with open(train_path, "a", encoding="utf-8") as out:
                out.write(f"__label__wiki {text}\n")

            num_examples_pos += 1
            print(num_examples_pos)
            if num_examples_pos >= MAX_POS:
                
                break

    # ========== 负样本：从 WARC.GZ 逐条抽取，数量对齐正样本 ==========
    num_examples_neg = 0
    with open(neg_warc_gz_path, "rb") as f:
        with tqdm(total=num_examples_pos, desc="Processing negative WARC", unit="rec") as pbar:
            for record in ArchiveIterator(f):
                if num_examples_neg >= num_examples_pos:
                    break

                if record.record_type != WarcRecordType.response:
                    continue

                html_bytes = record.reader.read()
                if not html_bytes:
                    continue

                text = run_extract_text_from_html_bytes(html_bytes)
                if not text:
                    continue

                text = run_text_preprocess(text)
                if not text or len(text) < MIN_CHARS:
                    continue

                with open(train_path, "a", encoding="utf-8") as out:
                    out.write(f"__label__cc {text}\n")

                num_examples_neg += 1
                pbar.update(1)

    print(f"Done. pos={num_examples_pos}, neg={num_examples_neg}, saved to: {train_path}")

def test_train_fasttest_model():
    import fasttext

    # 训练
    model = fasttext.train_supervised(
        input=os.path.join(DATA_PATH, "train.txt"), 
        lr=0.5, 
        epoch=5, 
        wordNgrams=2, 
        dim=100,
        verbose=2,
    )

    model.save_model(QUALITY_MODEL_PATH)

    print("训练完成, （训练集上）测试结果如下:")
    result = model.test(os.path.join(DATA_PATH, "train.txt"))
    print(f"Precision: {result[1]}")
    print(f"Recall:    {result[2]}")
    print(f"Tested samples: {result[0]}")



if __name__ == "__main__":
    ### Problem (extract_text) (b)
    #test_extract_text_from_warc_file()

    ### Problem (language_identification) (c)
    # test_identify_language()

    ### Problem (mask_pii) 5.
    ##test_mask_pii_from_warc()
    #test_nsfw_from_warc()
    ### Problem (quality_classifier) (a)
    test_form_dataset_quality_classifier()
    #test_train_fasttest_model()

    pass

    