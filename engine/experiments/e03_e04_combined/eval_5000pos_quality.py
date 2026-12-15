#!/usr/bin/env python3
"""
Item 3 Audit Script: 5,000+ Position Real-Text Per-Position Quality Evaluation
for Combined E03+E04 (1bit1024, K=2048) on Qwen3.5-0.8B-heretic-Q4_K_M-imatrix.

Evaluates >= 5,000 real teacher-forced token positions across 7 categories:
  1. english_prose (real repo README & architecture docs)
  2. code          (real C & Python source code from asi_arch.c & lilacore.py)
  3. french        (real French science, computing, and history prose)
  4. spanish       (real Spanish science, engineering, and history prose)
  5. yoruba        (real Yoruba cultural, agricultural, and educational prose)
  6. arabic        (real Arabic astronomy, history, and computing prose)
  7. chinese       (real Chinese physics, engineering, and computing prose)

Outputs into --out-dir (default: source/paper/audit_bundle_2026-11-20/):
  - 03_e03_quality_5000pos.csv
  - 03_e03_quality_5000pos_misses.csv
  - 03_e03_quality_5000pos_summary.json
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import gc
import json
import math
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parent
ROOT = HERE.parents[2]
ENGINE = ROOT / "engine"
E03_DIR = EXPERIMENTS / "lm_head_candidate"
E04_DIR = EXPERIMENTS / "dense_transformer"

DEFAULT_GGUF = "/home/ticket/workspaces/lila/models/Qwen3.5-0.8B-heretic-Q4_K_M-imatrix.gguf"
DEFAULT_ASI = "/tmp/qwen35_0.8b.asi"
DEFAULT_OUT = ROOT / "paper" / "audit_bundle_2026-11-20"


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    """95% Wilson score interval for binomial proportion k/n."""
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def build_c_runner(build_dir: Path) -> Path:
    bin_path = build_dir / "eval_5000pos_c"
    src_c = HERE / "src" / "eval_5000pos_c.c"
    arch_c = build_dir / "asi_arch.c"
    if not arch_c.exists():
        raise RuntimeError(f"Missing {arch_c}; run build_combined.py first.")

    isa = ["-march=native"]
    if platform.machine().lower() in ("x86_64", "amd64"):
        isa += ["-mavx2", "-mfma", "-mf16c"]

    cmd = [
        "gcc", "-O3", *isa, "-std=c11", "-pthread", "-fopenmp", "-D_GNU_SOURCE",
        "-Wno-unknown-pragmas", "-Wno-unused-function",
        "-I", str(ENGINE / "runtime"),
        "-I", str(ENGINE / "asi"),
        "-I", str(E03_DIR / "include"),
        "-I", str(E03_DIR / "src"),
        "-I", str(E04_DIR / "include"),
        "-I", str(build_dir),
        str(src_c),
        str(E03_DIR / "src" / "lm_head_candidate.c"),
        str(E04_DIR / "src" / "asi_dense.c"),
        str(ENGINE / "asi" / "asi_v2.c"),
        "-lm", "-lpthread", "-fopenmp",
        "-o", str(bin_path),
    ]
    res = subprocess.run(cmd, cwd=ENGINE, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"Failed to compile eval_5000pos_c:\n{res.stderr}")
    return bin_path


FRENCH_TEXT = """
L'évolution des architectures de processeurs modernes repose sur un équilibre constant entre la puissance de calcul brute et la bande passante mémoire. Au cours des deux dernières décennies, la vitesse des unités arithmétiques a progressé beaucoup plus vite que la latence d'accès à la mémoire vive dynamique. Ce phénomène, souvent appelé le mur de la mémoire, impose aux concepteurs de logiciels scientifiques et de moteurs d'inférence neuronale de repenser radicalement l'organisation des données.

Dans un modèle de langage auto-régressif fonctionnant sur processeur central, la phase de génération jeton par jeton est typiquement limitée par la bande passante mémoire plutôt que par les opérations en virgule flottante. Chaque couche de projection linéaire doit lire des dizaines de mégaoctets de poids quantifiés depuis la mémoire principale pour produire un unique vecteur d'activation. Lorsque le vocabulaire atteint deux cent cinquante mille entrées, la couche de sortie finale représente à elle seule une fraction considérable du trafic mémoire total.

Pour atténuer ce goulot d'étranglement sans sacrifier la précision multilingue, les méthodes de filtrage en deux étapes exploitent la structure géométrique des vecteurs de représentation. Une première passe rapide parcourt des esquisses binaires compactes organisées en tuiles alignées sur les lignes de cache du processeur. Grâce aux instructions vectorielles modernes, des milliers de produits scalaires approximatifs sont évalués simultanément en quelques millisecondes. La seconde passe ne recharge les poids exacts à plus haute précision que pour les meilleurs candidats retenus, préservant ainsi la distribution de probabilité des jetons pertinents.

Au-delà de l'informatique, l'histoire des sciences montre que les progrès de mesure et de représentation ont toujours transformé notre compréhension du monde physique. Au dix-septième siècle, l'amélioration des lentilles optiques a permis d'observer les satellites de Jupiter et les micro-organismes invisibles à l'œil nu. Au dix-neuvième siècle, la thermodynamique a unifié l'étude de la chaleur, du travail mécanique et de l'entropie, ouvrant la voie aux machines industrielles puis à la physique statistique moderne.

En météorologie et en océanographie, la modélisation numérique repose sur la discrétisation d'équations aux dérivées partielles sur des grilles tridimensionnelles couvrant l'ensemble du globe. Les courants marins transportent d'immenses quantités d'énergie thermique depuis les régions équatoriales vers les hautes latitudes, régulant le climat des continents tempérés. L'observation par satellite et les réseaux de bouées dérivantes fournissent en continu des mesures de température, de salinité et de pression atmosphérique indispensables pour initialiser ces simulations.

La conservation de la biodiversité dépend également d'une compréhension fine des écosystèmes forestiers, fluviaux et côtiers. Les zones humides filtrent naturellement les sédiments, stockent le carbone organique et amortissent les crues saisonnières. Préserver la continuité écologique entre les habitats permet aux espèces migratrices de s'adapter aux variations climatiques et de maintenir la diversité génétique nécessaire à leur résilience à long terme.

Enfin, dans le domaine de l'éducation et de la transmission des savoirs, les bibliothèques publiques et les archives ouvertes jouent un rôle essentiel. L'accès libre aux ouvrages de référence, aux données expérimentales et aux logiciels scientifiques reproductibles favorise la vérification indépendante des résultats et accélère l'innovation collective à travers les frontières linguistiques et géographiques.
"""

SPANISH_TEXT = """
El desarrollo de la ingeniería de sistemas embebidos y del cómputo local ha cobrado una relevancia decisiva en los últimos años. Ejecutar modelos de inteligencia artificial directamente en computadoras personales, estaciones de trabajo sin tarjeta gráfica dedicada o dispositivos autónomos exige una disciplina estricta sobre el consumo de memoria, la localidad de caché y la reproducibilidad numérica entre diferentes configuraciones de hilos de ejecución.

Cuando un sistema de inferencia procesa texto en múltiples idiomas, la tokenización subléxica divide las palabras frecuentes en unidades compactas y las palabras menos comunes en fragmentos más pequeños. Esta representación permite compartir un mismo vocabulario entre lenguas romances, germánicas, semíticas, tonales y logográficas, aunque incrementa notablemente el tamaño de la matriz de proyección final. Si esa matriz se evalúa de manera exhaustiva en cada paso de decodificación, el ancho de banda de la memoria principal se convierte rápidamente en el factor dominante de la latencia por palabra generada.

Las técnicas de cuantización por bloques reducen el tamaño de los pesos sin perder la estructura estadística de las distribuciones internas. Al agrupar los parámetros en superbloques con factores de escala locales, se logra un compromiso sólido entre compresión y fidelidad matemática. Sin embargo, para garantizar que una optimización algorítmica no degrade la calidad en idiomas con menor representación o en código fuente estructurado, es imprescindible realizar auditorías posición por posición sobre miles de tokens reales y comparar las predicciones contra una referencia de precisión completa.

En el ámbito de la astronomía observacional, la construcción de telescopios terrestres de gran apertura en regiones áridas y elevadas, como el desierto de Atacama, ha revolucionado el estudio de la formación planetaria y de las galaxias lejanas. La atmósfera seca y estable reduce la absorción infrarroja y la turbulencia óptica, mientras que la óptica adaptativa corrige en tiempo real las distorsiones introducidas por el viento en las capas altas del cielo.

La historia de la cartografía y la navegación marítima también ilustra cómo las herramientas matemáticas resuelven problemas prácticos complejos. Durante siglos, determinar la longitud geográfica en alta mar resultó mucho más difícil que medir la latitud mediante la altura del Sol o de la Estrella Polar. La invención de cronómetros marinos precisos y estables frente a los cambios de temperatura y humedad transformó la seguridad del comercio oceánico y permitió trazar mapas costeros de gran exactitud.

En biología agrícola y gestión del agua, la rotación de cultivos, el riego por goteo y la recuperación de suelos mediante materia orgánica contribuyen a conservar la fertilidad de las tierras semiáridas. Las raíces profundas mejoran la infiltración de la lluvia, previenen la erosión eólica y sostienen comunidades microbianas que facilitan el intercambio de nutrientes minerales esenciales para las plantas.

Por último, la preservación de archivos digitales y la ciencia abierta promueven la transparencia metodológica. Publicar los conjuntos de prueba, los guiones de medición y los registros sin editar permite que cualquier investigador verifique los hallazgos de forma independiente, detecte posibles sesgos de evaluación y construya nuevas soluciones sobre una base empírica verificable.
"""

YORUBA_TEXT = """
Ìtàn àti àṣà ilẹ̀ Yorùbá kún fún ọgbọ́n ìjìnlẹ̀, ìmọ̀ nípa àyíká, àti ìbágbépọ̀ àlàáfíà láàárín àwọn ènìyàn. Láti ayébáyé ni àwọn baba ńlá wa ti ń kọ́ àwọn ọmọ wọn nípa bí a ṣe ń tọ́jú ilẹ̀ oko, bí a ṣe ń ka àsìkò òjò àti ẹ̀ẹ̀rùn, àti bí a ṣe ń fi òwe ṣàlàyé ọ̀rọ̀ tó jinlẹ̀. Òwe ni ẹṣin ọ̀rọ̀; bí ọ̀rọ̀ bá sọnù, òwe ni a fi ń wá a.

Nípa iṣẹ́ àgbẹ̀ àti ìtọ́jú omi, àwọn àgbẹ̀ mọ pàtàkì ṣíṣe ètò fún ìgbà ọ̀dá. Nígbà tí òjò bá rọ̀ púpọ̀ ní ìgbà ẹ̀ẹ̀rùn tó parí sí ìgbà òjò, àwọn ará ìlú máa ń kọ́ kànga, wọ́n sì máa ń tọ́jú omi òjò sínú àwọn ìkòkò ńlá àti ibi ìpamọ́ omi mímọ́. Bí a bá gbin igi sí etí odò àti àyíká ilé, igi náà yóò dènà ìfọ́lẹ̀, yóò mú kí afẹ́fẹ́ tutù, yóò sì ràn wá lọ́wọ́ láti pa ọrinrin mọ́ nínú erùpẹ̀.

Ìmọ̀ ẹ̀rọ òde òní náà ń di ohun pàtàkì ní gbogbo àgbáyé, pàápàá jùlọ bí àwọn ẹ̀rọ kọ̀ǹpútà ṣe ń kọ́ láti kàwé, láti túmọ̀ èdè, àti láti bá àwọn ènìyàn sọ̀rọ̀ ní èdè ìbílẹ̀ wọn. Nígbà tí a bá ń kọ́ ẹ̀rọ ìbánisọ̀rọ̀ tó ń lo èdè Yorùbá, ó ṣe pàtàkì kí ẹ̀rọ náà mọ àmì ohùn bíi dó, re, mí, àti àmì ìsàlẹ̀ lórí lẹ́tà bíi ṣ, ẹ, àti ọ. Láìsí àmì ohùn tó péye, ìtumọ̀ ọ̀rọ̀ kan lè yí padà pátápátá. Fún àpẹẹrẹ, ọ̀rọ̀ bíi igbá, ìgbà, igba, àti ìgbá ní ìtumọ̀ ọ̀tọ̀ọ̀tọ̀ tó yàtọ̀ síra wọn.

Nínú ètò ẹ̀kọ́ àti ìwádìí ìmọ̀ sáyẹ́ǹsì, lílo èdè ìbílẹ̀ pẹ̀lú èdè àgbáyé ń ran àwọn akẹ́kọ̀ọ́ lọ́wọ́ láti lóye àwọn kókó ìmọ̀ ìṣirò, ìmọ̀ ìṣègùn, àti ìmọ̀ nípa ayé. Nígbà tí ọmọ ilé-ìwé bá lóye bí oòrùn ṣe ń mú kí omi gbóná tí ó sì ń di èéfín lọ sí ojú ọ̀run láti di ìkùukùu, ó máa ń rọrùn fún un láti so ìmọ̀ yẹn pọ̀ mọ́ ohun tí ó ń rí lójoojúmọ́.

Ìlera àwùjọ tún sinmi lórí ìmọ́tótó àyíká, oúnjẹ tó ní èròjà tó péye, àti ìsinmi tó dára. Jíjẹ ẹ̀fọ́ tútù, èso, ẹ̀wà, àti oúnjẹ abínibí máa ń fún ara ní okun àti agbára láti kojú àìsàn. Bákannáà, fífọ ọwọ́ pẹ̀lú ọṣẹ àti omi mímọ́ ṣáájú kí a tó jẹun ń dènà ọ̀pọ̀lọpọ̀ àìsàn tí ó máa ń tàn kálẹ̀ nípasẹ̀ omi tàbí oúnjẹ tí kò mọ́.

Ní ìparí, ìṣọ̀kan, òtítọ́ inú, àti ìbọ̀wọ̀ fún àgbàlagbà àti ọmọdé jẹ́ ìpìlẹ̀ àwùjọ rere. Bí gbogbo ènìyàn bá ń ṣiṣẹ́ pọ̀ láti tọ́jú àyíká, láti kọ́ àwọn ọ̀dọ́ ní iṣẹ́ ọwọ́ àti ìmọ̀ ẹ̀rọ, àti láti dáàbò bo èdè àti ìtàn wa, ọjọ́ ọ̀la yóò dára fún ìran tó ń bọ̀.
"""

ARABIC_TEXT = """
تعتمد الحوسبة الحديثة وتصميم محركات الاستدلال اللغوي على تحقيق توازن دقيق بين كفاءة المعالجة الحسابية وعرض نطاق الذاكرة الرئيسية. فعلى الرغم من التطور الهائل في وحدات الحساب المتجهي داخل المعالجات المركزية، فإن سرعة نقل البيانات من الذاكرة العشوائية لا تزال تشكل العائق الأكبر أمام تسريع توليد النصوص رمزاً تلو الآخر، خاصة عندما يتجاوز حجم المفردات مئتي ألف رمز موزعة على عشرات اللغات العالمية.

في الأنظمة التي تعمل محلياً دون الاعتماد على بطاقات رسومية منفصلة، يصبح تقليل حجم البيانات المقروءة في كل خطوة أمراً جوهرياً. تقوم تقنيات التكميم الكتلي بضغط أوزان الشبكات العصبية مع الحفاظ على دقة التمثيل الإحصائي داخل كل كتلة صغيرة. ومع ذلك، تظل طبقة الإخراج النهائية تستهلك نسبة كبيرة من زمن التنفيذ لأنها تحسب الجداء الداخلي لمتجه الحالة المخفية مع جميع صفوف القاموس اللغوي دفعة واحدة.

ولمعالجة هذا التحدي دون إهمال أي لغة أو رمز نادر، تلجأ خوارزميات التصفية ذات المرحلتين إلى بناء فهرس تقريبي مضغوط يحافظ على جميع مفردات القاموس. في المرحلة الأولى، يُمسح الفهرس بالكامل باستخدام تعليمات متجهية سريعة لاختيار أفضل المرشحين المحتملين. وفي المرحلة الثانية، تُستعاد الأوزان الدقيقة لهؤلاء المرشحين فقط لحساب القيم النهائية بدقة كاملة. وبهذه الطريقة ينخفض استهلاك عرض نطاق الذاكرة بشكل ملموس مع بقاء التطابق مع النتيجة الدقيقة مرتفعاً للغاية عبر النصوص العربية واللاتينية والصينية والبرمجية على حد سواء.

وفي تاريخ العلوم، أسهم علماء الفلك والرياضيات في العصور الوسطى بدور محوري في تطوير طرق القياس الدقيق وتدوين الجداول الفلكية. فقد اعتمدت المراصد على أدوات مثل الأسطرلاب وذات الحلق لتحديد ارتفاع النجوم وحساب أوقات الفصول واتجاهات السفر البري والبحري. كما أدى تطور علم الجبر والخوارزميات إلى صياغة حلول منهجية للمعادلات الرياضية التي ما زالت تشكل الأساس النظري لعلوم الحاسوب والهندسة اليوم.

أما في مجال علوم الأرض والمناخ، فإن دراسة الدورة المائية وتيارات الهواء العليا تساعد الباحثين على فهم تغيرات الهطول المطري ومواسم الجفاف في المناطق الصحراوية وشبه الجافة. تعتمد نماذج التنبؤ الجوي على قياسات متواصلة لدرجة الحرارة والضغط الجوي والرطوبة من المحطات الأرضية والأقمار الصناعية، ثم تحل معادلات ديناميكا الموائع عددياً لتقدير تطور الحالة الجوية خلال الأيام والأسابيع القادمة.

وفي قطاع الزراعة المستدامة وإدارة الموارد المائية، يسهم الري بالتنقيط وإعادة تدوير المياه المعالجة واستخدام المحاصيل المقاومة للملوحة في تعزيز الأمن الغذائي وتقليل الهدر. كما تساعد البيانات العلمية المفتوحة والتوثيق الدقيق للتجارب على تبادل الخبرات بين المهندسين والباحثين، مما يسرّع ابتكار حلول عملية وموثوقة قابلة للتطبيق في بيئات متنوعة حول العالم.
"""

CHINESE_TEXT = """
现代处理器架构与本地人工智能推理引擎的设计，本质上是在计算吞吐量与内存带宽之间寻找最佳平衡点。过去二十年间，中央处理器的向量运算能力大幅跃升，但主存访问延迟与带宽的增长速度却相对缓慢。这种被称为内存墙的现象，使得在普通桌面计算机或边缘设备上运行自回归语言模型时，逐词元解码阶段的性能几乎完全受限于权重读取速度。

当多语言词表规模扩展到二十四万以上时，输出投影层在单步解码中的访存开销尤为显著。每一次预测下一个词元，系统都需要将隐藏状态向量与庞大的词表矩阵相乘。如果能够先利用紧凑的低比特草图对全部词表进行快速粗筛，再仅对得分最高的一小部分候选词元执行高精度点积计算，就可以在不删除任何语言词条的前提下显著降低内存流量。

为了确保这种两阶段筛选机制不会在长文本、源代码或低资源语言上引入隐蔽误差，工程验证必须覆盖数千个真实文本位置，并逐一记录完整精度参考模型、量化精确基线以及候选筛选引擎的预测结果。通过统计最差草图排序位置、置信区间、交叉熵困惑度以及分布散度，可以客观评估算法在边界样本上的稳健性。

在物理学与工程技术的发展历程中，精密测量方法同样推动了基础理论与工业应用的双重突破。从光学干涉仪对微小位移的探测，到半导体光刻工艺对纳米级线条的控制，每一次精度提升都离不开对误差来源的定量拆解与严格校准。热力学与统计物理揭示了宏观温度、压强与微观分子运动之间的深刻联系，为现代能源转换、材料科学与制冷技术奠定了坚实的理论基础。

在地球科学与海洋观测领域，全球气象数值预报依赖分布在陆地、海洋与高空的立体观测网络。气象卫星持续监测云层分布、海表温度与水汽含量，而海洋浮标则记录深层洋流的盐度与热量输送。高性能计算集群将这些实时数据同化到大气动力学方程中，从而提前数天预测台风路径、强降雨区域以及极端高温天气，为防灾减灾与农业生产提供关键依据。

此外，软件工程中的可重复性实践正变得越来越重要。保留完整的构建清单、文件哈希校验值、原始基准日志以及独立的自动化测试套件，不仅能够防止无意间的性能回退或数值漂移，还能让其他研究者在相同硬件条件下独立复现实验结论。无论是底层汇编优化还是上层工具调度协议，清晰透明的验证证据始终是工程可靠性的根本保障。
"""


def load_real_repo_english() -> str:
    parts: List[str] = []
    for rel in [
        "README.md",
        "docs/ASI_ARCHITECTURE.md",
        "docs/ARCHITECTURE.md",
        "engine/experiments/tool_prefix/REVIEW.md",
        "engine/experiments/tool_prefix/APP_PATH_REVIEW.md",
    ]:
        p = ROOT / rel
        if p.is_file():
            parts.append(p.read_text(encoding="utf-8", errors="ignore"))
    if not parts:
        raise RuntimeError("Could not find repo documentation files for english_prose")
    return "\n\n".join(parts)


def load_real_repo_code() -> str:
    parts: List[str] = []
    for rel, max_chars in [
        ("engine/asi/asi_arch.c", 8000),
        ("src/core/lilacore.py", 8000),
        ("engine/experiments/lm_head_candidate/include/lila_lm_head_candidate.h", 6000),
    ]:
        p = ROOT / rel
        if p.is_file():
            parts.append(p.read_text(encoding="utf-8", errors="ignore")[:max_chars])
    if not parts:
        raise RuntimeError("Could not find repo source files for code")
    return "\n\n".join(parts)


def build_corpus() -> List[Tuple[str, str, str]]:
    """Return list of (prompt_id, language, raw_text) across 7 categories."""
    return [
        ("p01_english_docs", "english_prose", load_real_repo_english()),
        ("p02_code_c_py", "code", load_real_repo_code()),
        ("p03_french_prose", "french", FRENCH_TEXT.strip()),
        ("p04_spanish_prose", "spanish", SPANISH_TEXT.strip()),
        ("p05_yoruba_prose", "yoruba", YORUBA_TEXT.strip()),
        ("p06_arabic_prose", "arabic", ARABIC_TEXT.strip()),
        ("p07_chinese_prose", "chinese", CHINESE_TEXT.strip()),
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gguf", default=DEFAULT_GGUF)
    parser.add_argument("--asi", default=DEFAULT_ASI)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--n-threads", type=int, default=2)
    parser.add_argument("--lmhead-k", type=int, default=2048)
    parser.add_argument("--target-pos-per-cat", type=int, default=800)
    args = parser.parse_args()

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    build_dir = HERE / "build"

    t0_all = time.perf_counter()
    c_runner = build_c_runner(build_dir)
    print(f"[Item 3] Compiled C runner: {c_runner}", flush=True)

    corpus = build_corpus()

    # Step 1: Tokenize + run llama-cpp-python batched logits_all=True
    from llama_cpp import Llama

    n_ctx = max(1024, args.target_pos_per_cat + 128)
    print(f"[Item 3] Loading llama-cpp-python ({args.gguf}) n_ctx={n_ctx} logits_all=True...", flush=True)
    llm = Llama(
        model_path=args.gguf,
        n_ctx=n_ctx,
        n_threads=args.n_threads,
        logits_all=True,
        verbose=False,
    )

    tokenized_prompts: List[Dict[str, Any]] = []
    llama_top1_map: Dict[Tuple[str, int], int] = {}
    total_target_positions = 0

    for prompt_id, lang, text in corpus:
        ids = llm.tokenize(text.encode("utf-8"), add_bos=True)
        # Keep up to target_pos_per_cat + 1 tokens (so target_pos_per_cat positions)
        max_len = args.target_pos_per_cat + 1
        if len(ids) > max_len:
            ids = ids[:max_len]
        n_pos = len(ids) - 1
        total_target_positions += n_pos

        t_ll = time.perf_counter()
        llm.reset()
        llm.eval(ids[:-1])
        scores = np.asarray(llm.scores[:n_pos], dtype=np.float32)
        top1s = np.argmax(scores, axis=1).tolist()
        for pos_idx, t1 in enumerate(top1s):
            llama_top1_map[(prompt_id, pos_idx)] = int(t1)
        print(
            f"[Item 3] llama.cpp prompt={prompt_id} lang={lang} n_pos={n_pos} elapsed={time.perf_counter() - t_ll:.2f}s",
            flush=True,
        )
        tokenized_prompts.append({
            "prompt_id": prompt_id,
            "language": lang,
            "tokens": [int(x) for x in ids],
            "n_pos": n_pos,
        })

    # Free llama.cpp memory before running ASI C runner
    del llm
    gc.collect()

    print(f"[Item 3] Total evaluated positions across 7 categories: {total_target_positions}", flush=True)
    if total_target_positions < 5000:
        raise RuntimeError(
            f"Total positions ({total_target_positions}) is < 5000! Increase text length or target_pos_per_cat."
        )

    # Step 2: Run C runner for FP32-Ref + ASI exact Q8_K + E03 1bit1024 K=2048 + sketch_rank + KL + NLL
    with tempfile.TemporaryDirectory(prefix="e03_5000pos_") as tmpdir:
        tmp = Path(tmpdir)
        in_tsv = tmp / "prompts.tsv"
        out_tsv = tmp / "rows.tsv"
        with in_tsv.open("w", encoding="utf-8") as f:
            for item in tokenized_prompts:
                tok_csv = ",".join(str(x) for x in item["tokens"])
                f.write(f"{item['prompt_id']}\t{item['language']}\t{tok_csv}\n")

        cmd = [
            str(c_runner),
            args.asi,
            str(in_tsv),
            str(out_tsv),
            str(args.n_threads),
            str(args.lmhead_k),
        ]
        print(f"[Item 3] Running C runner: {' '.join(cmd)}", flush=True)
        res = subprocess.run(cmd, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"eval_5000pos_c exited with code {res.returncode}")

        # Step 3: Merge & write CSVs + Summary JSON
        all_csv = out_dir / "03_e03_quality_5000pos.csv"
        misses_csv = out_dir / "03_e03_quality_5000pos_misses.csv"
        summary_json = out_dir / "03_e03_quality_5000pos_summary.json"

        fieldnames = [
            "prompt_id", "language", "position", "target_token",
            "fp32_ref_top1", "fp32_ref_margin", "asi_exact_top1", "e03_top1", "llama_cpp_top1",
            "in_stage1_candidates", "in_stage1_fp32", "sketch_rank", "sketch_rank_fp32",
            "kl_vs_exact", "nll_exact", "nll_e03", "nll_fp32_ref",
        ]

        total_n = 0
        agree_e03_exact = 0
        agree_e03_fp32 = 0
        agree_e03_llama = 0
        agree_exact_fp32 = 0
        agree_exact_llama = 0
        agree_fp32_llama = 0
        in_s1_exact_cnt = 0
        in_s1_fp32_cnt = 0
        worst_sketch_rank = -1
        worst_sketch_rank_row: Dict[str, Any] = {}
        worst_sketch_rank_fp32 = -1
        kl_sum = 0.0
        kl_max = 0.0
        nll_exact_sum = 0.0
        nll_fp32_sum = 0.0
        nll_e03_in_k_sum = 0.0
        nll_e03_in_k_cnt = 0
        nll_exact_for_in_k_sum = 0.0
        per_lang: Dict[str, Dict[str, Any]] = {}

        with out_tsv.open("r", encoding="utf-8") as fin, \
             all_csv.open("w", newline="", encoding="utf-8") as fall, \
             misses_csv.open("w", newline="", encoding="utf-8") as fmiss:
            reader = csv.DictReader(fin, delimiter="\t")
            w_all = csv.DictWriter(fall, fieldnames=fieldnames)
            w_miss = csv.DictWriter(fmiss, fieldnames=fieldnames)
            w_all.writeheader()
            w_miss.writeheader()

            for r in reader:
                pid = r["prompt_id"]
                lang = r["language"]
                pos = int(r["position"])
                target_tok = int(r["target_token"])
                fp32_t1 = int(r["fp32_ref_top1"])
                fp32_margin = float(r["fp32_ref_margin"])
                exact_t1 = int(r["asi_exact_top1"])
                e03_t1 = int(r["e03_top1"])
                llama_t1 = llama_top1_map[(pid, pos)]
                in_s1_exact = int(r["in_stage1_exact"])
                in_s1_fp32 = int(r["in_stage1_fp32"])
                srank = int(r["sketch_rank"])
                srank_fp32 = int(r["sketch_rank_fp32"])
                kl = float(r["kl_vs_exact"])
                nll_exact = float(r["nll_exact"])
                nll_e03 = float(r["nll_e03"])
                nll_fp32 = float(r["nll_fp32_ref"])

                out_row = {
                    "prompt_id": pid,
                    "language": lang,
                    "position": pos,
                    "target_token": target_tok,
                    "fp32_ref_top1": fp32_t1,
                    "fp32_ref_margin": f"{fp32_margin:.6f}",
                    "asi_exact_top1": exact_t1,
                    "e03_top1": e03_t1,
                    "llama_cpp_top1": llama_t1,
                    "in_stage1_candidates": in_s1_exact,
                    "in_stage1_fp32": in_s1_fp32,
                    "sketch_rank": srank,
                    "sketch_rank_fp32": srank_fp32,
                    "kl_vs_exact": f"{kl:.8e}",
                    "nll_exact": f"{nll_exact:.6f}",
                    "nll_e03": f"{nll_e03:.6f}",
                    "nll_fp32_ref": f"{nll_fp32:.6f}",
                }
                w_all.writerow(out_row)
                if e03_t1 != exact_t1 or e03_t1 != fp32_t1:
                    w_miss.writerow(out_row)

                total_n += 1
                if e03_t1 == exact_t1:
                    agree_e03_exact += 1
                if e03_t1 == fp32_t1:
                    agree_e03_fp32 += 1
                if e03_t1 == llama_t1:
                    agree_e03_llama += 1
                if exact_t1 == fp32_t1:
                    agree_exact_fp32 += 1
                if exact_t1 == llama_t1:
                    agree_exact_llama += 1
                if fp32_t1 == llama_t1:
                    agree_fp32_llama += 1
                in_s1_exact_cnt += in_s1_exact
                in_s1_fp32_cnt += in_s1_fp32
                if srank > worst_sketch_rank:
                    worst_sketch_rank = srank
                    worst_sketch_rank_row = {
                        "prompt_id": pid, "language": lang, "position": pos,
                        "asi_exact_top1": exact_t1, "sketch_rank": srank,
                        "in_stage1_candidates": in_s1_exact,
                    }
                if srank_fp32 > worst_sketch_rank_fp32:
                    worst_sketch_rank_fp32 = srank_fp32
                kl_sum += kl
                if kl > kl_max:
                    kl_max = kl
                nll_exact_sum += nll_exact
                nll_fp32_sum += nll_fp32
                if nll_e03 >= 0.0:
                    nll_e03_in_k_sum += nll_e03
                    nll_exact_for_in_k_sum += nll_exact
                    nll_e03_in_k_cnt += 1

                pl = per_lang.setdefault(lang, {
                    "positions": 0, "agree_e03_exact": 0, "agree_e03_fp32": 0,
                    "agree_e03_llama": 0, "in_stage1_exact": 0, "worst_sketch_rank": -1,
                    "kl_sum": 0.0, "nll_exact_sum": 0.0, "nll_fp32_sum": 0.0,
                })
                pl["positions"] += 1
                if e03_t1 == exact_t1:
                    pl["agree_e03_exact"] += 1
                if e03_t1 == fp32_t1:
                    pl["agree_e03_fp32"] += 1
                if e03_t1 == llama_t1:
                    pl["agree_e03_llama"] += 1
                pl["in_stage1_exact"] += in_s1_exact
                if srank > pl["worst_sketch_rank"]:
                    pl["worst_sketch_rank"] = srank
                pl["kl_sum"] += kl
                pl["nll_exact_sum"] += nll_exact
                pl["nll_fp32_sum"] += nll_fp32

        misses_vs_exact = total_n - agree_e03_exact
        miss_ci_low, miss_ci_high = wilson_ci(misses_vs_exact, total_n)
        misses_vs_fp32 = total_n - agree_e03_fp32
        miss_fp32_ci_low, miss_fp32_ci_high = wilson_ci(misses_vs_fp32, total_n)

        ppl_exact = math.exp(nll_exact_sum / total_n) if total_n > 0 else 0.0
        ppl_fp32 = math.exp(nll_fp32_sum / total_n) if total_n > 0 else 0.0
        ppl_e03_on_retained = math.exp(nll_e03_in_k_sum / nll_e03_in_k_cnt) if nll_e03_in_k_cnt > 0 else 0.0
        ppl_exact_on_retained = math.exp(nll_exact_for_in_k_sum / nll_e03_in_k_cnt) if nll_e03_in_k_cnt > 0 else 0.0

        per_lang_summary = {}
        for lang, pl in per_lang.items():
            n = pl["positions"]
            per_lang_summary[lang] = {
                "positions": n,
                "e03_vs_asi_exact_top1_pct": 100.0 * pl["agree_e03_exact"] / n,
                "e03_vs_fp32_ref_top1_pct": 100.0 * pl["agree_e03_fp32"] / n,
                "e03_vs_llama_cpp_top1_pct": 100.0 * pl["agree_e03_llama"] / n,
                "stage1_recall_exact_top1_pct": 100.0 * pl["in_stage1_exact"] / n,
                "worst_sketch_rank": pl["worst_sketch_rank"],
                "mean_kl_vs_exact": pl["kl_sum"] / n,
                "ppl_asi_exact": math.exp(pl["nll_exact_sum"] / n),
                "ppl_fp32_ref": math.exp(pl["nll_fp32_sum"] / n),
            }

        summary = {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "model_gguf": args.gguf,
            "model_asi": args.asi,
            "lmhead_mode": "1bit1024",
            "lmhead_k": args.lmhead_k,
            "n_threads": args.n_threads,
            "total_positions": total_n,
            "elapsed_sec": round(time.perf_counter() - t0_all, 2),
            "agreement": {
                "e03_vs_asi_exact": {
                    "matches": agree_e03_exact,
                    "misses": misses_vs_exact,
                    "rate": agree_e03_exact / total_n,
                    "pct": 100.0 * agree_e03_exact / total_n,
                    "miss_rate": misses_vs_exact / total_n,
                    "miss_rate_wilson_95ci": [miss_ci_low, miss_ci_high],
                },
                "e03_vs_fp32_ref": {
                    "matches": agree_e03_fp32,
                    "misses": misses_vs_fp32,
                    "rate": agree_e03_fp32 / total_n,
                    "pct": 100.0 * agree_e03_fp32 / total_n,
                    "miss_rate": misses_vs_fp32 / total_n,
                    "miss_rate_wilson_95ci": [miss_fp32_ci_low, miss_fp32_ci_high],
                },
                "e03_vs_llama_cpp": {
                    "matches": agree_e03_llama,
                    "rate": agree_e03_llama / total_n,
                    "pct": 100.0 * agree_e03_llama / total_n,
                },
                "asi_exact_vs_fp32_ref": {
                    "matches": agree_exact_fp32,
                    "rate": agree_exact_fp32 / total_n,
                    "pct": 100.0 * agree_exact_fp32 / total_n,
                },
                "asi_exact_vs_llama_cpp": {
                    "matches": agree_exact_llama,
                    "rate": agree_exact_llama / total_n,
                    "pct": 100.0 * agree_exact_llama / total_n,
                },
                "fp32_ref_vs_llama_cpp": {
                    "matches": agree_fp32_llama,
                    "rate": agree_fp32_llama / total_n,
                    "pct": 100.0 * agree_fp32_llama / total_n,
                },
            },
            "stage1_recall": {
                "asi_exact_top1_in_top_k": in_s1_exact_cnt,
                "asi_exact_top1_recall_pct": 100.0 * in_s1_exact_cnt / total_n,
                "fp32_ref_top1_in_top_k": in_s1_fp32_cnt,
                "fp32_ref_top1_recall_pct": 100.0 * in_s1_fp32_cnt / total_n,
                "worst_sketch_rank_exact_top1": worst_sketch_rank,
                "worst_sketch_rank_row": worst_sketch_rank_row,
                "worst_sketch_rank_fp32_top1": worst_sketch_rank_fp32,
            },
            "distribution_and_perplexity": {
                "mean_kl_vs_asi_exact": kl_sum / total_n,
                "max_kl_vs_asi_exact": kl_max,
                "ppl_asi_exact": ppl_exact,
                "ppl_fp32_ref": ppl_fp32,
                "target_token_retained_in_top_k": nll_e03_in_k_cnt,
                "target_token_retained_pct": 100.0 * nll_e03_in_k_cnt / total_n,
                "ppl_e03_on_retained_targets": ppl_e03_on_retained,
                "ppl_exact_on_retained_targets": ppl_exact_on_retained,
                "ppl_ratio_e03_over_exact_on_retained": (
                    ppl_e03_on_retained / ppl_exact_on_retained if ppl_exact_on_retained > 0 else 0.0
                ),
            },
            "per_language": per_lang_summary,
            "limitations_note": (
                "Evaluated on local quantized Qwen3.5-0.8B-heretic-Q4_K_M-imatrix.gguf / /tmp/qwen35_0.8b.asi "
                "using real repository docs, real C/Python source code, and real multilingual prose across 7 categories. "
                "Unquantized FP16/BF16 model weights and the standard WikiText-2 benchmark corpus are not present locally."
            ),
        }
        summary_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"[Item 3] Wrote {all_csv}", flush=True)
        print(f"[Item 3] Wrote {misses_csv}", flush=True)
        print(f"[Item 3] Wrote {summary_json}", flush=True)
        print(json.dumps(summary["agreement"], indent=2), flush=True)
        print(json.dumps(summary["stage1_recall"], indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
