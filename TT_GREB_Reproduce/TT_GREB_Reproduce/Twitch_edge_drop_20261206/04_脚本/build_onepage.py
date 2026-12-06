"""Build a one-page Chinese summary (Word) of the Twitch edge-drop experiments."""
import json
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

WORKSPACE = Path(r"C:\Users\yc\Documents\deepseek-harness\default-workspace")
STATS = json.loads((WORKSPACE / "ttgreb_stats.json").read_text(encoding="utf-8"))
OUT = WORKSPACE / "Twitch边删除实验_一页小结.docx"

s40 = STATS["sage_edge40_gpu"]
s50 = STATS["sage_edge50_gpu"]
v40 = STATS["v10_edge40"]
v50 = STATS["v10_edge50"]

BODY, HEAD, LATIN = "宋体", "黑体", "Times New Roman"
BODY_PT = 10


def set_font(run, east=BODY, latin=LATIN, size=None, bold=None, color=None):
    run.font.name = latin
    run._element.rPr.rFonts.set(qn("w:eastAsia"), east)
    if size is not None:
        run.font.size = Pt(size)
    if bold is not None:
        run.font.bold = bold
    if color is not None:
        run.font.color.rgb = color


def style_font(style, east=BODY, latin=LATIN, size=BODY_PT, bold=False):
    style.font.name = latin
    style.font.size = Pt(size)
    style.font.bold = bold
    rpr = style.element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    for key in ("w:eastAsia", "w:ascii", "w:hAnsi"):
        rfonts.set(qn(key), east if key == "w:eastAsia" else latin)


def shade(cell, hex_color):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_color)
    tc_pr.append(shd)


def para(text="", size=BODY_PT, bold_prefix=None, indent=False, space_after=2,
         space_before=0, align=None):
    p = document.add_paragraph()
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.space_before = Pt(space_before)
    p.paragraph_format.line_spacing = 1.12
    if indent:
        p.paragraph_format.first_line_indent = Pt(19)
    if align is not None:
        p.alignment = align
    if bold_prefix:
        r = p.add_run(bold_prefix)
        set_font(r, size=size, bold=True)
    if text:
        r = p.add_run(text)
        set_font(r, size=size)
    return p


def heading(text):
    p = document.add_paragraph()
    p.paragraph_format.space_before = Pt(7)
    p.paragraph_format.space_after = Pt(2)
    r = p.add_run(text)
    set_font(r, east=HEAD, latin="Arial", size=11.5, bold=True,
             color=RGBColor(0x1F, 0x38, 0x64))


document = Document()
core = document.core_properties
core.title = "Twitch × TT-GREB 边删除实验小结"
core.subject = "40%/50% 无向边删除，GraphSAGE，10 个评价种子"
core.author = "TT-GREB 复现实验"

section = document.sections[0]
section.page_width = Cm(21.0)
section.page_height = Cm(29.7)
section.top_margin = Cm(1.8)
section.bottom_margin = Cm(1.6)
section.left_margin = Cm(2.0)
section.right_margin = Cm(2.0)

style_font(document.styles["Normal"])

# title
p = document.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.space_after = Pt(1)
r = p.add_run("Twitch × TT-GREB 边删除实验小结")
set_font(r, east=HEAD, latin="Arial", size=17, bold=True, color=RGBColor(0x1F, 0x38, 0x64))

p = document.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.space_after = Pt(6)
r = p.add_run("Twitch：DE 训练 / ENGB 验证 / ES·FR·PTBR·RU·TW 测试｜GraphSAGE｜五域平均 ROC-AUC")
set_font(r, size=8, color=RGBColor(0x55, 0x55, 0x55))

p2 = document.add_paragraph()
p2.alignment = WD_ALIGN_PARAGRAPH.CENTER
p2.paragraph_format.space_after = Pt(7)
r = p2.add_run("运行环境：RTX 4060 Laptop · PyTorch 2.6.0+cu124 · PyG 2.6.1 · 10 个评价种子（2–11）")
set_font(r, size=8, color=RGBColor(0x55, 0x55, 0x55))

heading("一、做法")
para("对每个测试图取唯一无向边，按固定随机种子删除 40% 或 50%，节点与特征不变。冻结 GraphSAGE "
     "骨干（参数与 BatchNorm 缓冲区均不变），只优化 TT-GREB 适配器：对节点特征与边权做重加权，"
     "原型分支下降、环境分支上升交替执行 20 步，适配过程不接收测试标签。同一 checkpoint 下比较 "
     "ERM 基线与适配后预测。50% 条件按论文规模跑 10 个评价种子（2–11）。", indent=True)

heading("二、结果")
table = document.add_table(rows=1, cols=6)
table.style = "Table Grid"
table.alignment = WD_TABLE_ALIGNMENT.CENTER
headers = ["条件", "评价种子", "基线 AUC (%)", "适配 AUC (%)", "平均提升 (pp)", "为正种子"]
for i, h in enumerate(headers):
    cell = table.rows[0].cells[i]
    cell.text = ""
    pr = cell.paragraphs[0]
    pr.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pr.paragraph_format.space_after = Pt(0)
    r = pr.add_run(h)
    set_font(r, size=8.5, bold=True)
    shade(cell, "E8EEF7")
rows = [
    ("50% 删边", "10（2–11）", v50["baseline"], v50["adapted"], v50["delta_pp"], "10/10"),
    ("40% 删边", "10（2–11）", v40["baseline"], v40["adapted"], v40["delta_pp"], "10/10"),
    ("40% 删边", "3（2–4）", s40["baseline"], s40["adapted"], s40["delta_pp"], "3/3"),
    ("50% 删边", "3（2–4）", s50["baseline"], s50["adapted"], s50["delta_pp"], "3/3"),
]
for row in rows:
    cells = table.add_row().cells
    values = [row[0], row[1], f"{row[2]:.4f}", f"{row[3]:.4f}", f"+{row[4]:.4f}", row[5]]
    for i, value in enumerate(values):
        cells[i].text = ""
        pr = cells[i].paragraphs[0]
        pr.alignment = WD_ALIGN_PARAGRAPH.RIGHT if i >= 2 else WD_ALIGN_PARAGRAPH.CENTER
        pr.paragraph_format.space_after = Pt(0)
        r = pr.add_run(value)
        set_font(r, size=8.5, bold=(i == 4))
widths = [2.3, 2.6, 2.9, 2.9, 3.1, 2.2]
for row in table.rows:
    for i, w in enumerate(widths):
        row.cells[i].width = Cm(w)

para("", size=2, space_after=0)
for prefix, text in [
    ("50% 条件：", "提升 +0.1958 pp（σ = 0.0548），10 个评价种子全部为正；50 条逐域记录 48 条为正，"
                   "两条负值均在 RU。"),
    ("逐域分布：", "TW +0.276 ＞ PTBR +0.258 ＞ ES +0.213 ＞ FR +0.164 ＞ RU +0.067，域间差异明显大于条件差异。"),
    ("可复现性：", "40% 条件重跑与包内存档逐行一致（平均提升差 3.5e-6 pp），脚本、checkpoint 与随机种子链路自洽。"),
    ("扰动趋势：", "删边 40%→50% 时基线下降 0.17–0.27 pp，适配收益反而上升；"
                   "“50% 优于 40%”在 3 种子与 10 种子两种规模下均成立。"),
]:
    p = document.add_paragraph(style="List Bullet")
    p.paragraph_format.space_after = Pt(1)
    p.paragraph_format.line_spacing = 1.12
    p.paragraph_format.left_indent = Cm(0.55)
    r = p.add_run(prefix)
    set_font(r, size=BODY_PT, bold=True)
    r = p.add_run(text)
    set_font(r, size=BODY_PT)

heading("三、结论")
para("结构受损时，TT-GREB 适配能稳定挽回少量性能：收益方向在 10 个种子上无例外，但量级仅 "
     "0.15–0.23 个百分点，与种子标准差同阶。因此可支持“适配在结构扰动这一失效模式下有效”的有限结论，"
     "不支持“普遍优于 ERM”或“达到论文报告提升幅度”的表述（原始无扰动图上收益仅 1e-5 pp 量级，本身即对照）。",
     indent=True)

heading("四、局限")
for i, text in enumerate([
    "删边为合成扰动（均匀随机、固定种子），不代表真实链路缺失或对抗攻击；",
    "适配配置由更早的验证流程锁定，本次未重新选参，存在选择效应；",
    "三种子版本略高估效应量（+0.171 / +0.226 → 10 种子的 +0.150 / +0.196）；",
    "10 种子复核使用 v10 重训 checkpoint，与三种子主表不是同一批模型，两表绝对值不可逐项相减；",
    "包内无作者源码，本工作定位为同一实现下的抗干扰扩展，不是论文 Table 1 复现。",
]):
    p = document.add_paragraph()
    p.paragraph_format.space_after = Pt(1)
    p.paragraph_format.line_spacing = 1.12
    p.paragraph_format.left_indent = Cm(0.85)
    p.paragraph_format.first_line_indent = Cm(-0.5)
    r = p.add_run(f"{i + 1}. {text}")
    set_font(r, size=BODY_PT)

heading("五、产出")
para("结果：results/twitch/sage_edge40_gpu、sage_edge50_gpu、sage_edge40_v10_10seeds_gpu、"
     "sage_edge50_v10_10seeds_gpu 下的 summary.json；图：ttgreb_edge50_10seeds_paper.png（论文用）、"
     "ttgreb_edge50_10seeds_terminal.png（运行截图）；完整报告：Twitch边删除扩展实验_TT-GREB总结.docx（9 页）。",
     indent=True)

document.save(OUT)
print("saved", OUT, OUT.stat().st_size)
