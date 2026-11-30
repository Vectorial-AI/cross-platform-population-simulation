"""
build_stylometry.py
-------------------
The classical stylometric suite for the style layer. CPU only, no neural models, no API,
full corpus, no sampling, no truncation. Independent of the Neurobiber / StyleDistance layer.

Every feature is a plain count taken per unique post text and POOLED per group (sum of counts
over sum of words / chars / posts), the standard estimator; per-post rates on tweet-length text
are far too noisy to average.

Preprocessing for word-level and character-level features: URLs, @-mentions and #hashtags are
removed first (they are counted separately), so link text does not leak into the word or
character profiles. Counts that describe layout use the original text.

FEATURE FAMILIES (source in brackets)
  mfw          the N most frequent words, ranked on platform-balanced relative frequency
               [Burrows 2002 Delta; Hoover 2004]
  wordlen      word-length distribution (1..14+ letters) and mean word length [Mendenhall 1887]
  punct        13 punctuation marks per 1000 characters [standard stylometric baseline, Stamatatos 2009]
  lex          register lexicons per 1000 words: amplifiers, downtoners, emphatics, hedges, conjuncts,
               modals, private/public/suasive verbs, pronoun classes, quantifiers, WH words, adverbials,
               subordinators, negation, contractions, nominalizations, gerunds, laughter, be/do/have,
               prepositions [word lists and rules from BiberPlus (Alkiek et al. 2025, MIT licence),
               after Biber 1988; no part-of-speech tagging, so POS-conditioned rules are approximated]
  orth         social-media orthography per 1000 words: word lengthening [Brody & Diakopoulos 2011],
               ALL-CAPS words, repeated !/? runs, emoticons, numerals
  layout       paragraphs and bullet lines per post (simple counts, no literature source)
  sent         mean and SD of sentence length, sentences per post
  readability  Flesch Reading Ease [Flesch 1948], Flesch-Kincaid grade [Kincaid et al. 1975],
               syllables per word (vowel-group heuristic, comparable across groups, not exact)
  diversity    MATTR over a sliding window [Covington & McFall 2010]; posts shorter than the window
               do not contribute and the share that does is reported
  habit        uppercase ratio, emoji / URL / hashtag / @-mention / line-break / ellipsis rates,
               post length in words [writing-habit features]
  chargram     the K most frequent character 3-grams, platform-balanced, pooled shares
               [Stamatatos 2013]
  --- further families ---
  fw           Koppel et al. 2005 function words (512, as shipped with JStylo) per 1000 words; a function-word
               block separate from the MFW block [Koppel, Schler and Argamon 2009; Writeprints, Abbasi and Chen 2008]
  letter       26 letter frequencies (share of letters) [Writeprints]
  lex2         register lexica per 1000 words: netspeak / abbreviations, swear, assent, filler (category names after
               LIWC-22, Boyd et al. 2022; word lists our own), number substitutions (STEL, Wegmann and Nguyen 2021),
               misspellings (Writeprints list, 5,513), share of British spellings (our pair list)
  orth +       digits per 1000 characters, share of all-lowercase posts, capitalised words [Pavlick and Tetreault 2016]
  sent +       sentence-type shares by terminal punctuation, sentence-length histogram, lowercase sentence starts
  readability +  Gunning Fog, Automated Readability Index, polysyllable rate
  richness     on fixed 50-word segments (remainder dropped, no truncation of what is measured): TTR, hapax share,
               Sichel's S, Yule's K, Simpson's D, Honore's R, Brunet's W, entropy [Tweedie and Baayen 1998;
               quanteda textstat_lexdiv]; MTLD on the whole post, threshold 0.72 [McCarthy and Jarvis 2010]
  habit +      share of hashtags in a trailing block, posts opening with an @-mention [Pavalanathan and Eisenstein 2015],
               retweet share [Rangel and Rosso 2019]
  chargram_ap  the K most frequent affix- and punctuation-typed character 3-grams [Sapkota et al. NAACL 2015]
  pos          14 Universal POS tag rates and 33 Penn tag rates per 1000 tokens (from build_pos_layer.py)
  posbg        the 60 most frequent POS bigrams, share of bigrams [Weerasinghe et al. 2021]
  grammar      29 grammatical rates per 1000 tokens (passives, nominalisations, tense and aspect, clause types,
               coordination, pronoun persons ...) after Biber 1988 / BiberPlus, plus lexical density, the
               Heylighen-Dewaele F-score, dependency distance, parse-tree depth, clauses per sentence
  Cosine Delta [Evert et al. 2017] is reported beside Burrows Delta in the deltas and the homogeneity check.
  --- controls and statistics ---
  --filter       drops retweets, templated posting and non-English rows using the flags from build_filter_layer.py
                 (Lui and Baldwin 2014 vote; Lucy and Bamman 2021 template filter); per-rule counts are reported
  author level   pooled rates per author x audience x platform cell (>= --min-author-words); one-way ANOVA per feature
                 for platform, and for audience within each platform, with Benjamini-Hochberg across features and
                 omega^2 [Okada 2013; Lakens 2013; Card et al. 2020 on pseudo-replication] -> stylo_author_anova.parquet
  bootstrap      --bootstrap draws over AUTHORS of every audience x platform profile rate (95% percentile CIs) and a 90% CI
                 for the platform omega^2 -> stylo_profile_ci.parquet. Audience and contrast renderings only mention
                 features whose CIs exclude the comparison value, and quote the raw rates beside the z-score.
  two-way        per platform, audience x topic cells: R^2 of topic alone, audience alone and the additive model
                 (alternating weighted means); the audience increment given topic is the audience signal that is not
                 topic mix [after Mikros and Argiri 2007] -> stylo_twoway.parquet
  topic-matched  audience identification restricted to audiences sharing a topic on a platform (author-disjoint halves)
                 [content control after Wegmann et al. 2022]

GROUPS: platform | audience x platform | topic x platform | audience x topic x platform

OUTPUTS (current directory)
  stylo_meta.json          MFW list, character 3-grams, alphabet size, lexicon definitions, settings
  stylo_unique.parquet     text_id + every per-text count (+ mattr_sum)
  stylo_rows.parquet       post_id, audience_type, platform, canonical_topic, text_id
  stylo_cells.parquet      pooled rates and z-scores for every group at all four levels
  stylo_deltas.json        audience x platform: per-family Delta, Burrows Delta (MFW), JSD, and
                           target-minus-source z-deltas for every ordered platform pair
  stylo_renderings.json    plain-language profile and contrast per audience x platform
  stylo_checks.txt         platform separability and topic leakage per family, length-controlled
                           separability, platform Delta, PCA plots
  stylo_plot_posts.png, stylo_plot_cells.png

USAGE
  python build_stylometry.py                    # full run
  python build_stylometry.py --limit 20000      # smoke test
  python build_stylometry.py --reuse            # skip counting, rebuild profiles / checks
  python build_stylometry.py --chargrams 0      # disable the character 3-gram family

REFERENCES
  Burrows (2002) Literary and Linguistic Computing 17(3):267-287.
  Hoover (2004) Literary and Linguistic Computing 19(4):453-475.
  Stamatatos (2009) JASIST 60(3); Stamatatos (2013) on character n-gram robustness.
  Biber (1988) Variation across Speech and Writing; Alkiek et al. (2025) arXiv:2502.18590 (BiberPlus).
  Covington & McFall (2010) Journal of Quantitative Linguistics 17(2):94-100.
  Brody & Diakopoulos (2011) EMNLP, pp. 562-570.
  Mendenhall (1887) Science; Flesch (1948) J. Applied Psychology; Kincaid et al. (1975) Navy report.
Requires: numpy, pandas, pyarrow, scikit-learn, matplotlib
"""

import argparse, base64, functools, hashlib, io, json, math, os, re, sys, time, warnings, zlib
from string import ascii_lowercase
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from itertools import combinations, permutations

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", message="Mean of empty slice")
warnings.filterwarnings("ignore", message="Degrees of freedom <= 0")

if sys.platform == "win32" and hasattr(sys.stdout, "buffer"):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")


def _find_input(name="final_dataset_v4.csv"):
    d = os.path.abspath(".")
    for _ in range(5):
        p = os.path.join(d, name)
        if os.path.exists(p):
            return p
        d = os.path.dirname(d)
    return name


IN_FILE = _find_input()
PLATFORMS = ["linkedin", "reddit", "quora", "twitter"]
META_COLS = ["post_id", "audience_type", "platform", "canonical_topic", "post_text"]
CHUNK = 20_000                       # texts per worker task
WL_MAX = 14
TRI_SPACE = 1 << 24                  # 3 bytes per trigram key

# --- BiberPlus lexicons (Alkiek et al. 2025, MIT licence; after Biber 1988) ---
# Lower-cased single words and multi-word phrases per category. Three corrections to the source lists are
# applied and documented in stylo_meta.json: conjunct entries split across lines ('in', 'particular', 'as',
# 'a result') are replaced by the phrases 'in particular' and 'as a result'; abbreviations containing periods
# are dropped (punctuation is removed before tokenising); 'instead of' is dropped (first word already counted).
LEX_ORDER = ["amplifiers", "downtoners", "emphatics", "hedges", "conjuncts", "possibility_modals", "necessity_modals", "predictive_modals", "private_verbs", "public_verbs", "suasive_verbs", "seem_appear", "first_person", "second_person", "third_person", "pronoun_it", "indefinite_pronouns", "quantifiers", "quantifier_pronouns", "demonstratives", "wh_words", "time_adverbials", "place_adverbials", "concessive_sub", "conditional_sub", "other_sub", "synthetic_negation", "laughter", "be_forms", "do_forms", "have_forms", "prepositions"]
LEX_NAMES = ["amplifiers", "downtoners", "emphatics", "hedges", "conjuncts (however, therefore)", "possibility modals", "necessity modals", "predictive modals", "private verbs (think, believe)", "public verbs (say, claim)", "suasive verbs (recommend, insist)", "seem/appear verbs", "first person pronouns", "second person pronouns", "third person pronouns", "pronoun 'it'", "indefinite pronouns", "quantifiers", "quantifier pronouns", "demonstratives", "WH words", "time adverbials", "place adverbials", "concessive subordinators (although, though)", "conditional subordinators (if, unless)", "other adverbial subordinators", "synthetic negation (no, neither, nor)", "laughter acronyms (lol, haha)", "forms of 'be'", "forms of 'do'", "forms of 'have'", "prepositions"]
BIBER_LEX = {"amplifiers": {"name": "amplifiers","words": ["absolutely","altogether","completely","enormously","entirely","extremely","fully","greatly","highly","intensely","perfectly","strongly","thoroughly","totally","utterly","very"],"phrases": []},"downtoners": {"name": "downtoners","words": ["almost","barely","hardly","merely","mildly","nearly","only","partially","partly","practically","scarcely","slightly","somewhat"],"phrases": []},"emphatics": {"name": "emphatics","words": ["just","more","most","really"],"phrases": ["a lot","for sure","such a"]},"hedges": {"name": "hedges","words": ["maybe"],"phrases": ["at about","more or less","something like"]},"conjuncts": {"name": "conjuncts (however, therefore)","words": ["alternatively","consequently","conversely","furthermore","hence","however","instead","likewise","moreover","namely","nevertheless","nonetheless","notwithstanding","otherwise","similarly","therefore","thus"],"phrases": ["as a consequence","as a result","by comparison","by contrast","for example","for instance","in addition","in any case","in any event","in comparison","in conclusion","in consequence","in contrast","in other words","in particular","in sum","in summary","on the contrary","on the other hand"]},"possibility_modals": {"name": "possibility modals","words": ["can","could","may","might"],"phrases": []},"necessity_modals": {"name": "necessity modals","words": ["must","ought","should"],"phrases": []},"predictive_modals": {"name": "predictive modals","words": ["shall","shan't","will","won't","would"],"phrases": []},"private_verbs": {"name": "private verbs (think, believe)","words": ["accept","accepted","accepting","accepts","anticipate","anticipated","anticipates","anticipating","ascertain","ascertained","ascertaining","ascertains","assume","assumed","assumes","assuming","believe","believed","believes","believing","calculate","calculated","calculates","calculating","check","checked","checking","checks","conclude","concluded","concludes","concluding","conjecture","conjectured","conjectures","conjecturing","consider","considered","considering","considers","decide","decided","decides","deciding","deduce","deduced","deduces","deducing","deem","deemed","deeming","deems","demonstrate","demonstrated","demonstrates","demonstrating","determine","determined","determines","determining","discern","discerned","discerning","discerns","discover","discovered","discovering","discovers","doubt","doubted","doubting","doubts","dream","dreamed","dreaming","dreams","dreamt","ensure","ensured","ensures","ensuring","establish","established","establishes","establishing","estimate","estimated","estimates","estimating","expect","expected","expecting","expects","fancied","fancies","fancy","fancying","fear","feared","fearing","fears","feel","feeling","feels","felt","find","finding","finds","foresaw","foresee","foreseeing","foresees","forget","forgets","forgetting","forgot","forgotten","found","gather","gathered","gathering","gathers","guess","guessed","guesses","guessing","hear","heard","hearing","hears","held","hold","holding","holds","hope","hoped","hopes","hoping","imagine","imagined","imagines","imagining","implied","implies","imply","implying","indicate","indicated","indicates","indicating","infer","inferred","inferring","infers","insure","insured","insures","insuring","judge","judged","judges","judging","knew","know","knowing","known","knows","learn","learned","learning","learns","learnt","mean","meaning","means","meant","note","noted","notes","notice","noticed","notices","noticing","noting","observe","observed","observes","observing","perceive","perceived","perceives","perceiving","presume","presumed","presumes","presuming","presuppose","presupposed","presupposes","presupposing","pretend","pretended","pretending","prove","proved","proves","proving","realise","realised","realises","realising","realize","realized","realizes","realizing","reason","reasoned","reasoning","reasons","recall","recalled","recalling","recalls","reckon","reckoned","reckoning","reckons","recognise","recognised","recognises","recognising","recognize","recognized","recognizes","recognizing","reflect","reflected","reflecting","reflects","remember","remembered","remembering","remembers","reveal","revealed","revealing","reveals","saw","see","seeing","seen","sees","sense","sensed","senses","sensing","show","showed","showing","shown","shows","signified","signifies","signify","signifying","suppose","supposed","supposes","supposing","suspect","suspected","suspecting","suspects","think","thinking","thinks","thought","understand","understanding","understands","understood"],"phrases": []},"public_verbs": {"name": "public verbs (say, claim)","words": ["acknowledge","acknowledged","acknowledges","acknowledging","add","added","adding","adds","admit","admits","admitted","admitting","affirm","affirmed","affirming","affirms","agree","agreed","agreeing","agrees","allege","alleged","alleges","alleging","announce","announced","announces","announcing","argue","argued","argues","arguing","assert","asserted","asserting","asserts","bet","bets","betting","boast","boasted","boasting","boasts","certified","certifies","certify","certifying","claim","claimed","claiming","claims","comment","commented","commenting","comments","complain","complained","complaining","complains","concede","conceded","concedes","conceding","confess","confessed","confesses","confessing","confide","confided","confides","confiding","confirm","confirmed","confirming","confirms","contend","contended","contending","contends","convey","conveyed","conveying","conveys","declare","declared","declares","declaring","denied","denies","deny","denying","disclose","disclosed","discloses","disclosing","exclaim","exclaimed","exclaiming","exclaims","explain","explained","explaining","explains","forecast","forecasted","forecasting","forecasts","foretell","foretelling","foretells","foretold","guarantee","guaranteed","guaranteeing","guarantees","hint","hinted","hinting","hints","insist","insisted","insisting","insists","maintain","maintained","maintaining","maintains","mention","mentioned","mentioning","mentions","object","objected","objecting","objects","predict","predicted","predicting","predicts","proclaim","proclaimed","proclaiming","proclaims","promise","promised","promises","promising","pronounce","pronounced","pronounces","pronouncing","prophesied","prophesies","prophesy","prophesying","protest","protested","protesting","protests","remark","remarked","remarking","remarks","repeat","repeated","repeating","repeats","replied","replies","reply","replying","report","reported","reporting","reports","said","say","saying","says","state","stated","states","stating","submit","submits","submitted","submitting","suggest","suggested","suggesting","suggests","swear","swearing","swears","swore","sworn","testified","testifies","testify","testifying","vow","vowed","vowing","vows","warn","warned","warning","warns","write","writes","writing","written","wrote"],"phrases": []},"suasive_verbs": {"name": "suasive verbs (recommend, insist)","words": ["agree","agreed","agreeing","agrees","allow","allowed","allowing","allows","arrange","arranged","arranges","arranging","ask","asked","asking","asks","beg","begged","begging","begs","command","commanded","commanding","commands","concede","conceded","concedes","conceding","decide","decided","decides","deciding","decree","decreed","decreeing","decrees","demand","demanded","demanding","demands","desire","desired","desires","desiring","determine","determined","determines","determining","enjoin","enjoined","enjoining","enjoins","ensure","ensured","ensures","ensuring","entreat","entreated","entreating","entreats","grant","granted","granting","grants","insist","insisted","insisting","insists","instruct","instructed","instructing","instructs","intend","intended","intending","intends","move","moved","moves","moving","ordain","ordained","ordaining","ordains","order","ordered","ordering","orders","pledge","pledged","pledges","pledging","pray","prayed","praying","prays","prefer","preferred","preferring","prefers","pronounce","pronounced","pronounces","pronouncing","propose","proposed","proposes","proposing","recommend","recommended","recommending","recommends","request","requested","requesting","requests","require","required","requires","requiring","resolve","resolved","resolves","resolving","rule","ruled","rules","ruling","stipulate","stipulated","stipulates","stipulating","suggest","suggested","suggesting","suggests","urge","urged","urges","urging","vote","voted","votes","voting"],"phrases": []},"seem_appear": {"name": "seem/appear verbs","words": ["appear","appeared","appears","seem","seemed","seems"],"phrases": []},"first_person": {"name": "first person pronouns","words": ["i","me","my","myself","our","ourselves","us","we"],"phrases": []},"second_person": {"name": "second person pronouns","words": ["thee","thou","thy","thyself","you","your","yourself","yourselves"],"phrases": []},"third_person": {"name": "third person pronouns","words": ["he","her","herself","him","himself","his","she","their","them","themselves","they"],"phrases": []},"pronoun_it": {"name": "pronoun 'it'","words": ["it","its","itself"],"phrases": []},"indefinite_pronouns": {"name": "indefinite pronouns","words": ["anybody","anyone","anything","everybody","everyone","everything","nobody","none","nothing","nowhere","somebody","someone","something"],"phrases": []},"quantifiers": {"name": "quantifiers","words": ["all","any","each","every","few","many","much","several","some"],"phrases": []},"quantifier_pronouns": {"name": "quantifier pronouns","words": ["anybody","anyone","anything","everybody","everyone","everything","somebody","someone","something"],"phrases": []},"demonstratives": {"name": "demonstratives","words": ["that","these","this","those"],"phrases": []},"wh_words": {"name": "WH words","words": ["how","however","what","whatever","when","whenever","where","wherever","whether","whichever","whoever","whomever","why"],"phrases": []},"time_adverbials": {"name": "time adverbials","words": ["afterwards","again","earlier","early","eventually","formerly","immediately","initially","instantly","late","lately","later","momentarily","now","nowadays","once","originally","presently","previously","recently","shortly","simultaneously","subsequently","to-day","to-morrow","to-night","today","tomorrow","tonight","yesterday"],"phrases": []},"place_adverbials": {"name": "place adverbials","words": ["aboard","above","abroad","across","ahead","alongside","around","ashore","astern","away","behind","below","beneath","beside","downhill","downstairs","downstream","east","far","hereabouts","indoors","inland","inshore","inside","locally","near","nearby","north","nowhere","outdoors","outside","overboard","overland","overseas","south","underfoot","underground","underneath","uphill","upstairs","upstream","west"],"phrases": []},"concessive_sub": {"name": "concessive subordinators (although, though)","words": ["although","tho","though"],"phrases": []},"conditional_sub": {"name": "conditional subordinators (if, unless)","words": ["if","unless"],"phrases": []},"other_sub": {"name": "other adverbial subordinators","words": ["insofar","since","whereas","whereby","whereupon","while","whilst"],"phrases": ["as long as","as soon as","forasmuch as","inasmuch as","insofar as","insomuch as","so that","such that"]},"synthetic_negation": {"name": "synthetic negation (no, neither, nor)","words": ["neither","no","nor"],"phrases": []},"laughter": {"name": "laughter acronyms (lol, haha)","words": ["aha","ahaha","ahha","bahaha","csl","haha","hahaha","hahahaah","hahahaha","heehee","heh","hehe","ijdl","jajajaja","lmao","lmaoo","lol","lolol","lololol","lool","lqtm","muahahah","mwahaha","rofl","roofl"],"phrases": []},"be_forms": {"name": "forms of 'be'","words": ["am","are","aren't","be","been","being","is","isn't","was","wasn't","were","weren't"],"phrases": []},"do_forms": {"name": "forms of 'do'","words": ["did","didn't","do","does","doesn't","doing","don't","done"],"phrases": []},"have_forms": {"name": "forms of 'have'","words": ["had","has","hasdn't","hasn't","have","haven't","having"],"phrases": []},"prepositions": {"name": "prepositions","words": ["against","amid","amidst","among","amongst","at","besides","between","by","despite","during","except","for","from","in","into","minus","notwithstanding","of","off","on","onto","opposite","out","per","plus","pro","re","than","through","throughout","thru","to","toward","towards","upon","versus","via","vs","with","within","without"],"phrases": []}}

# --- text patterns ---
LETTER = r"[^\W\d_]"
WORD_RE = re.compile(rf"{LETTER}+(?:'{LETTER}+)*")
EMOJI_RE = re.compile("[\U0001F300-\U0001FAFF\U00002600-\U000027BF\U0001F1E6-\U0001F1FF]")
URL_RE = re.compile(r"https?://\S+|www\.\S+")
HASHTAG_RE = re.compile(r"(?<!\w)#\w+")
MENTION_RE = re.compile(r"(?<!\w)@\w+")
SENT_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")
ELLIPSIS_RE = re.compile(r"\.{3,}|\u2026")
ELONG_RE = re.compile(r"\b\w*?([^\W\d_])\1{2,}\w*\b")
ALLCAPS_RE = re.compile(r"\b[A-Z]{3,}\b")
REPP_RE = re.compile(r"[!?]{2,}")
EMOTICON_RE = re.compile(r"(?<!\w)(?:[:;=]-?[)(DPpOo/\\|]|<3|[xX]D)(?!\w)")
NUM_RE = re.compile(r"\b\d[\d,.]*\b")
PARA_RE = re.compile(r"\n\s*\n")
BULLET_RE = re.compile(r"(?m)^\s*(?:[-*\u2022\u25AA\u25CF\u25E6\u2013\u2014]|\d{1,2}[.)])\s+")
# English function words (BiberPlus function_words list, MIT licence). Used only to flag posts that are likely
# not English: English text puts a large share of its tokens in this list, other languages almost none.
EN_FW = frozenset(["a", "about", "after", "all", "and", "another", "any", "anyone", "anything", "around", "as", "at", "because", "before", "both", "but", "by", "each", "enough", "every", "everybody", "everyone", "everything", "few", "for", "from", "he", "her", "him", "his", "i", "if", "in", "into", "it", "its", "least", "many", "me", "mine", "more", "most", "much", "my", "myself", "no", "nobody", "not", "nothing", "of", "off", "on", "or", "our", "over", "she", "since", "some", "somebody", "someone", "something", "such", "than", "that", "the", "their", "theirs", "them", "there", "these", "they", "this", "those", "through", "to", "until", "us", "we", "what", "whatever", "which", "while", "who", "with", "without", "yet", "you", "your", "yourself"])
NOMZ_SUFFIX = ("ity", "tion", "sion", "ment", "ness", "tions", "sions", "ments", "nesses")
NOMZ_STOP = {"city"}

# --- further word lists (sources in the docstring) ---
def _unpack(b64):
    return zlib.decompress(base64.b64decode(b64)).decode().split("\n")
# Koppel et al. 2005 function words (512) and the Writeprints misspelling list (5,513), both as shipped with
# JStylo (Drexel PSAL, jsan_resources). Embedded so the script stays one file.
KOPPEL_FW = _unpack("eNpFVm2WrCoM/M9GZl22YssdhB4+mvGt/lVVsOccqYoYQgghuLjlkXsjvr1b1jWXLaTnnxQvyCXXCmp9iZPYvTdfDMdStj8Jqs8lJMMK28/slsPh5QsvESbimdkfM2eKxS8bzMUKtdiO3J9QjmO5YOjEIy2YS5gj5XZw1nSxPfImzsmT2iHX0zWggx5rmrXkzuEFIqzWsOETZEzi8DzcY1m/3cPjWZdeyT4B9lwow+4GovWHj3kAk1/aAZYpowpujAlo2Hh4hoEhxpDTzRyWCQj743KrW7E4NLgJxAJJCM/qS2MYJyPia054SXQDYvU/3aem/h43Q1mhAAOb2/xSAHtIofmPgBFw9qWusLFx1JbxYA0Ee+c8WzYZAd64Zxs933J/tL3Hj0CLeSRBCc8Deh0DeqEJ7/zX88v5ZT0AJQZEiHw5L1Uhw3ULmEHiTbdm8HcXO5QHPvo3R4r4NWLvfFIKMQV8gc+mQgVLXIhFYKJlkSQuU4JlkkTLJf+7+lebpG+/vid2tOJPhnR3O4K9+8GGCfawa1WT4RylidQHa0UU+Jrk3B7oslBvOJVIQja5DcZpAnIg0CxAgG7uRWDTTkGfe/kQjZYlfYvzScAydn7y5WS6P90T2V3kzdM3tkrQsg93LBsb0+LAYYfSgSOFZj2V0KgGzwnW/dZg9PivjYAqAMQ4j5R23EqFGVAFPu7uCCfblNFve35kPION4/NQXA4c7+K3m+FAcAFTBc4Uvk40+BN2hwOFSNezIxtDWnFsU9NSccQ9DKBi8USDMveTBWyhixRQp8AtOzgTtN7Ah9M0zdPgUWhqdPqf+9cRj28XXWRgCJgpLiwS0aOmRsQXDcNi+PYCKoBGqHxvcyNg/XQny965qKFWnXyWNI4QIeksnbPUnJ9ScwbktPaVkBkrFV8F4OySauNaTti95HdyCZMkFg/Cw+RIsi1IirkQ71pJwklwiZMRlIK3AC8kKlclXSR7UUamjEfHMPEIEj52s/VgOlRGln9mUkICoClnssvripKe7QDlHQ9bY4Mb+XCICEuno6nMSpq5i7CJOw4LsTtFWI0UfVYRGMGpQqsCH9+eErubEkURfbkX9/fly7G8qnvhugwPbMoULvcqvvZzUd8tqvcdcq8fQX0Bfr1KfkyV/MY0m/txP50Vu7jCe42Az2WR67hBufTin4td33bdVVcXFPi6IFMqdrT6lfeRUeR73FACqgqkUPv2kbBDdRbWyRpESXtponUhTV09eLsTG5FJVXHmqw59tVNfdezroSvLyPTmpVUDclfJBukl4s7V8Mtm/hnTAUgTpfk7/YKA14xHiVozAwBQilFgIpAtmySFEztLaaB+TYHpVZGArrZA3/vj79KtPEC1Q6M53KnRMdea3GozVA0xIDQBlo3NYhOEYqjeUzDTC2ISrFIsE218sX8SSFV4CRBfEd0gm8bFmsclCstmKMeC3RK3QKcpKnySpMQZ7cTjt0zz5e7mHxqp8p/sFjSyaHElyPUyFcU8NO3oNAnbDGej/YxnQ262jPpUcKxbZpf+KI2gVDqdHrhn8GMVeYuSubhx56IkKmnqIfsju+5wEOC/EDen2P7dIPL3xTMgPanYgKwC42oPkcgRvfK/dzI/vvAgKbCW+Wl+eDv9VLwRPusYjj4PuxsHSwR/OIfHgx0bOhDAoo43UR16tx9XJeOw7CEpnwcTZFiCkO7O4g2lC14mK2MkTUVtKe4NZLDdHkJqh/kps9FHIH0C8XOeFlA1CPdbpQUsDDFT5AFca4gEhJqAi5fENBj6qRwqAeOuAGMWgF93ucvjqWy4/5gdF+7JC7mHBqeImIWEhZHeoiKohrzIrr+a/d//0Qam4Q==")
MISSPELL = frozenset(_unpack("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"))
FW_INDEX = {w: i for i, w in enumerate(KOPPEL_FW)}
# Register lexica. Category names follow LIWC-22 (netspeak, swear, assent, filler); the word lists are our own
# and are reported as such. Leet / number substitution follows the STEL dimension (Wegmann and Nguyen 2021).
NETSPEAK = frozenset("lol lmao rofl omg wtf idk imo imho tbh btw fyi brb ttyl smh ngl irl afaik iirc lmk dm rn bc b/c w/ w/o thx ty pls plz ppl tho thru ur u r ya yall y'all gonna wanna gotta kinda sorta dunno cuz coz bruh fam tbf fwiw icymi tl;dr tldr ikr nvm jk ftw asap faq diy np yolo bff".split())
SWEAR = frozenset("damn hell crap shit fuck fucking fucked bullshit ass asshole bitch bastard piss pissed sucks suck".split())
ASSENT = frozenset("yes yeah yep yup ok okay sure agreed absolutely exactly indeed right cool fine".split())
FILLER = frozenset("um uh umm uhh hmm hmmm er erm like literally basically honestly actually".split())
LEET = frozenset("2day 2moro 2morrow 4u 4ever b4 gr8 l8r m8 sk8 w8 h8 2nite str8 any1 some1 no1 every1 2u 4 2".split())
# British / American spelling pairs (our list; pairs only, no suffix rules, so coverage is partial but precise)
_BA = [("colour","color"),("colours","colors"),("favourite","favorite"),("favourites","favorites"),("behaviour","behavior"),("behaviours","behaviors"),("honour","honor"),("labour","labor"),("neighbour","neighbor"),("neighbours","neighbors"),("flavour","flavor"),("humour","humor"),("rumour","rumor"),("endeavour","endeavor"),("harbour","harbor"),("centre","center"),("centres","centers"),("metre","meter"),("metres","meters"),("litre","liter"),("theatre","theater"),("fibre","fiber"),("organise","organize"),("organised","organized"),("organising","organizing"),("organisation","organization"),("organisations","organizations"),("realise","realize"),("realised","realized"),("realising","realizing"),("recognise","recognize"),("recognised","recognized"),("analyse","analyze"),("analysed","analyzed"),("analysing","analyzing"),("optimise","optimize"),("optimised","optimized"),("optimisation","optimization"),("prioritise","prioritize"),("prioritised","prioritized"),("specialise","specialize"),("specialised","specialized"),("utilise","utilize"),("utilised","utilized"),("apologise","apologize"),("emphasise","emphasize"),("summarise","summarize"),("minimise","minimize"),("maximise","maximize"),("customise","customize"),("customised","customized"),("monetise","monetize"),("monetisation","monetization"),("categorise","categorize"),("defence","defense"),("licence","license"),("offence","offense"),("practise","practice"),("travelling","traveling"),("travelled","traveled"),("traveller","traveler"),("cancelled","canceled"),("cancelling","canceling"),("modelling","modeling"),("modelled","modeled"),("labelled","labeled"),("labelling","labeling"),("counselling","counseling"),("fulfil","fulfill"),("enrol","enroll"),("enrolment","enrollment"),("instalment","installment"),("programme","program"),("programmes","programs"),("catalogue","catalog"),("dialogue","dialog"),("analogue","analog"),("cheque","check"),("grey","gray"),("tyre","tire"),("kerb","curb"),("mum","mom"),("learnt","learned"),("whilst","while"),("amongst","among"),("ageing","aging"),("judgement","judgment"),("aluminium","aluminum"),("maths","math"),("storey","story"),("towards","toward"),("afterwards","afterward"),("jewellery","jewelry"),("pyjamas","pajamas"),("cosy","cozy"),("mould","mold"),("plough","plow"),("sceptical","skeptical"),("skilful","skillful"),("paralyse","paralyze"),("artefact","artifact"),("aeroplane","airplane"),("draught","draft"),("manoeuvre","maneuver"),("oestrogen","estrogen"),("paediatric","pediatric"),("encyclopaedia","encyclopedia"),("archaeology","archeology"),("anaemia","anemia"),("foetus","fetus"),("haemorrhage","hemorrhage"),("mediaeval","medieval"),("orthopaedic","orthopedic")]
BRITISH = frozenset(b for b, _ in _BA); AMERICAN = frozenset(a for _, a in _BA)
LEX2_KEYS = ["netspeak", "swear", "assent", "filler", "leet", "misspell", "british", "american"]
LEX2_SETS = [NETSPEAK, SWEAR, ASSENT, FILLER, LEET, MISSPELL, BRITISH, AMERICAN]
SEG_W = 50                                    # fixed segment length for the vocabulary-richness battery (same window as MATTR)
MTLD_TTR = 0.72                               # McCarthy and Jarvis 2010
MTLD_MIN = 50                                 # MTLD is only formed for posts with at least this many words
TITLECASE_RE = re.compile(r"\b[A-Z][a-z]+\b")
TRAIL_HT_RE = re.compile(r"(?:(?<!\w)#\w+[\s.,!]*)+$")
RT_RE = re.compile(r"^\s*RT\s+@")
SENT_TYPES = ["sent_q", "sent_excl", "sent_period", "sent_noterm"]
SL_BINS = [(1, 5), (6, 10), (11, 20), (21, 30), (31, 10**9)]
SL_KEYS = ["sl_1_5", "sl_6_10", "sl_11_20", "sl_21_30", "sl_31p"]
SL_NAMES = ["1-5 word sentences", "6-10 word sentences", "11-20 word sentences", "21-30 word sentences", "31+ word sentences"]
SEG_KEYS = ["seg_n", "seg_V", "seg_V1", "seg_V2", "seg_S2", "seg_H_milli", "mtld_tokens2", "mtld_factors_milli"]
EXTRA_KEYS = ["digits", "polysyl", "all_lower_post", "titlecase_words", "hashtags_trailing", "mentions_initial", "rt_post", "lower_sent_start", "cap_sent_start"]
# typed character 3-grams (Sapkota et al. NAACL 2015): only the affix and punctuation types are kept,
# which is the subset they found to transfer across topics
TRI_TYPES = ["prefix", "suffix", "space-prefix", "space-suffix", "beg-punct", "mid-punct", "end-punct"]
POS_BG_K = 60                                 # POS bigrams kept from the 289 (by pooled frequency)

PUNCT = [".", ",", ";", ":", "!", "?", "'", '"', "(", ")", "-", "/", "*"]
PUNCT_KEYS = ["period", "comma", "semicolon", "colon", "exclam", "question", "apostrophe", "dquote",
              "lparen", "rparen", "hyphen", "slash", "asterisk"]
PUNCT_NAMES = ["periods", "commas", "semicolons", "colons", "exclamation marks", "question marks", "apostrophes",
               "double quotes", "opening parentheses", "closing parentheses", "hyphens", "slashes", "asterisks"]
CORE = ["chars", "words", "word_chars", "letters", "upper", "emoji", "urls", "hashtags", "mentions", "linebreaks", "ellipses"]
SENT = ["sent_n", "sent_sum", "sent_sumsq"]
ORTH = ["elong", "allcaps", "rep_punct", "emoticons", "numerals"]
ORTH_NAMES = ["elongated words (sooo)", "ALL-CAPS words", "repeated !/? runs", "emoticons", "numerals"]
LAYOUT = ["paragraphs", "bullets"]
LAYOUT_NAMES = ["paragraphs per post", "bullet lines per post"]
FAMILIES = ["mfw", "fw", "wordlen", "letter", "punct", "lex", "lex2", "orth", "layout", "sent", "readability", "diversity",
            "richness", "habit", "pos", "posbg", "grammar", "chargram", "chargram_ap"]
NOT_RENDERED = ["chargram", "chargram_ap", "letter", "posbg", "fw"]      # unreadable in prose; still used in every statistic
RENDER_FAMILIES = [f for f in FAMILIES if f not in NOT_RENDERED]
CG_FAMILIES = ["chargram", "chargram_ap"]


def log(msg):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def text_id(s):
    return hashlib.blake2b(s.encode("utf-8", "replace"), digest_size=12).hexdigest()


def norm(s):
    return s.replace("\u2019", "'").replace("\u2018", "'")


def clean_text(t):
    t = URL_RE.sub(" ", t)
    t = MENTION_RE.sub(" ", t)
    return HASHTAG_RE.sub(" ", t)


# --- lexicon lookup tables (built at import, also inside workers) ---
WORD2CATS = {}
PHRASES = []
for _ci, _key in enumerate(LEX_ORDER):
    for _w in BIBER_LEX[_key]["words"]:
        WORD2CATS.setdefault(_w, []).append(_ci)
    for _p in BIBER_LEX[_key]["phrases"]:
        PHRASES.append((_ci, f" {_p} "))
WORD2CATS = {k: tuple(v) for k, v in WORD2CATS.items()}
N_LEX = len(LEX_ORDER)
RULE_KEYS = ["contractions", "analytic_negation", "nominalizations", "gerunds"]
RULE_NAMES = ["contractions", "analytic negation (not, n't)", "nominalizations (-tion, -ment, -ness, -ity)", "long gerunds (-ing, 10+ letters)"]
PRMD_CI = LEX_ORDER.index("predictive_modals")


@functools.lru_cache(maxsize=None)
def syllables(w):
    w = w.replace("'", "")
    g = len(re.findall(r"[aeiouy]+", w))
    if g > 1 and w.endswith("e") and not w.endswith(("le", "ee", "ye")):
        g -= 1
    if g > 1 and w.endswith("ed") and not w.endswith(("ted", "ded")):
        g -= 1
    return max(1, g)


def mattr_sum(toks, W):
    n = len(toks)
    if n < W:
        return 0.0, 0
    cnt, types = {}, 0
    for t in toks[:W]:
        if t in cnt:
            cnt[t] += 1
        else:
            cnt[t] = 1
            types += 1
    total = types
    for i in range(W, n):
        old = toks[i - W]
        cnt[old] -= 1
        if cnt[old] == 0:
            types -= 1
        new = toks[i]
        if cnt.get(new, 0) == 0:
            types += 1
        cnt[new] = cnt.get(new, 0) + 1
        total += types
    return total / W, n - W + 1


# --- column schema ---
def count_columns(mfw, k_cg):
    cols = [f"w_{w}" for w in mfw]
    cols += [f"wl_{i}" for i in range(1, WL_MAX + 1)]
    cols += [f"p_{k}" for k in PUNCT_KEYS]
    cols += CORE + SENT + ["syllables", "mattr_ok", "mattr_windows", "en_fw"]
    cols += [f"lx_{k}" for k in LEX_ORDER] + [f"lx_{k}" for k in RULE_KEYS]
    cols += ORTH + LAYOUT
    cols += [f"cg_{i}" for i in range(k_cg)] + ["cg_total"]
    cols += [f"fw_{w}" for w in KOPPEL_FW]
    cols += [f"lt_{c}" for c in ascii_lowercase]
    cols += SENT_TYPES + SL_KEYS + EXTRA_KEYS
    cols += [f"lx2_{k}" for k in LEX2_KEYS]
    cols += SEG_KEYS
    cols += [f"cga_{i}" for i in range(k_cg)] + ["cga_total"]
    return cols


# --- workers ---
G = {}


class _Amap(dict):
    def __missing__(self, k):
        return 255


def _init(cfg):
    G.clear()
    G.update(cfg)
    if cfg.get("alphabet") is not None:
        G["amap"] = _Amap({ord(c): i for i, c in enumerate(cfg["alphabet"])})


def _prep(t):
    t = norm(t)
    clean = clean_text(t)
    return t, clean, clean.lower()


def pass1a_chunk(item):
    p, texts = item
    wc, cc = Counter(), Counter()
    for s in texts:
        _, _, low = _prep(s)
        wc.update(WORD_RE.findall(low))
        cc.update(" ".join(low.split()))
    return p, wc, cc


def _tri_keys(s, amap):
    if len(s) < 3:
        return None
    a = np.frombuffer(s.translate(amap).encode("latin-1"), dtype=np.uint8)
    return (a[:-2].astype(np.uint32) << 16) | (a[1:-1].astype(np.uint32) << 8) | a[2:]


class _Cmap(dict):
    """char -> class code: 0 word character, 1 space, 2 punctuation / symbol"""
    def __missing__(self, k):
        ch = chr(k)
        v = ord("1") if ch == " " else (ord("0") if ch.isalnum() else ord("2"))
        self[k] = v
        return v


CMAP = _Cmap()


def _typed_tri_keys(s, amap, keys):
    """Keys of the affix- and punctuation-typed trigram occurrences (type * TRI_SPACE + key), after Sapkota et al. 2015.
    prefix / suffix: first / last three characters of a word of 4+ characters; space-prefix / space-suffix:
    space plus the first two / last two characters of a word; beg- / mid- / end-punct: a punctuation mark in
    that position (mutually exclusive, tested in that order). Whole-word, mid-word and multi-word types are dropped."""
    c = np.frombuffer(s.translate(CMAP).encode("latin-1"), dtype=np.uint8) - ord("0")
    n = len(c)
    c0, c1, c2 = c[:-2], c[1:-1], c[2:]
    w = c == 0
    start = w & np.r_[True, ~w[:-1]]
    end = w & np.r_[~w[1:], True]
    wid = np.cumsum(start) - 1
    L = np.zeros(n, dtype=np.int64)
    if w.any():
        L[w] = np.bincount(wid[w])[wid[w]]
    allw = (c0 == 0) & (c1 == 0) & (c2 == 0)
    p0, p1, p2 = c0 == 2, c1 == 2, c2 == 2
    types = [allw & start[:-2] & (L[:-2] >= 4), allw & end[2:] & (L[2:] >= 4),
             (c0 == 1) & (c1 == 0) & (c2 == 0), (c0 == 0) & (c1 == 0) & (c2 == 1),
             p0, ~p0 & p1, ~p0 & ~p1 & p2]
    out = [keys[m].astype(np.uint32) + np.uint32(t * TRI_SPACE) for t, m in enumerate(types) if m.any()]
    return np.concatenate(out) if out else None


def pass1b_chunk(item):
    p, texts = item
    ks, kt = [], []
    for s in texts:
        _, _, low = _prep(s)
        s1 = " ".join(low.split())
        k = _tri_keys(s1, G["amap"])
        if k is not None:
            ks.append(k)
            t = _typed_tri_keys(s1, G["amap"], k)
            if t is not None:
                kt.append(t)
    if not ks:
        z = np.zeros(0, np.uint32)
        return p, z, z, z, z
    u, c = np.unique(np.concatenate(ks), return_counts=True)
    if kt:
        ut, ct = np.unique(np.concatenate(kt), return_counts=True)
    else:
        ut, ct = np.zeros(0, np.uint32), np.zeros(0, np.uint32)
    return p, u.astype(np.uint32), c.astype(np.uint32), ut.astype(np.uint32), ct.astype(np.uint32)


def mtld_factors(toks):
    """McCarthy and Jarvis 2010: number of factors (runs until TTR drops to MTLD_TTR), forward plus backward,
    with the partial final factor. MTLD = 2 * len(toks) / this."""
    def one(seq):
        f, seen, n = 0.0, set(), 0
        for t in seq:
            n += 1
            seen.add(t)
            if len(seen) / n <= MTLD_TTR:
                f += 1.0; seen = set(); n = 0
        if n:
            f += (1.0 - len(seen) / n) / (1.0 - MTLD_TTR)
        return f
    return one(toks) + one(toks[::-1])


def segment_spectrum(toks):
    """Over consecutive SEG_W-word segments (no truncation, the remainder is dropped): number of segments and the
    sums of types V, hapax V1, dis legomena V2, sum of squared frequencies S2, and entropy (milli-nats)."""
    n_seg = len(toks) // SEG_W
    V = V1 = V2 = S2 = 0
    H = 0.0
    for k in range(n_seg):
        c = Counter(toks[k * SEG_W:(k + 1) * SEG_W])
        V += len(c)
        for v in c.values():
            if v == 1:
                V1 += 1
            elif v == 2:
                V2 += 1
            S2 += v * v
            p = v / SEG_W
            H -= p * math.log(p)
    return n_seg, V, V1, V2, S2, int(round(1000 * H))


def features_chunk(texts):
    mfw_index, n_mfw, k_cg, W = G["mfw_index"], len(G["mfw"]), G["k_cg"], G["mattr_w"]
    cols = count_columns(G["mfw"], k_cg)
    ix = {c: i for i, c in enumerate(cols)}
    C = len(cols)
    out = np.zeros((len(texts), C), dtype=np.uint32)
    ms = np.zeros(len(texts), dtype=np.float64)
    wl0, p0, lx0, rl0 = ix["wl_1"], ix["p_period"], ix["lx_" + LEX_ORDER[0]], ix["lx_" + RULE_KEYS[0]]
    o0, l0, cg0 = ix[ORTH[0]], ix[LAYOUT[0]], (ix["cg_0"] if k_cg else None)
    sel_map = G.get("sel_map")
    fw0, lt0, st0, sl0, lx20, sg0 = ix["fw_" + KOPPEL_FW[0]], ix["lt_a"], ix[SENT_TYPES[0]], ix[SL_KEYS[0]], ix["lx2_" + LEX2_KEYS[0]], ix[SEG_KEYS[0]]
    cga0 = ix["cga_0"] if k_cg else None
    ap_sorted, ap_col = G.get("ap_sorted"), G.get("ap_col")
    for r, raw in enumerate(texts):
        t, clean, low = _prep(raw)
        row = [0] * C
        for k_, ch in enumerate(ascii_lowercase):
            row[lt0 + k_] = low.count(ch)
        row[ix["digits"]] = sum(map(str.isdigit, clean))
        row[ix["titlecase_words"]] = len(TITLECASE_RE.findall(clean))
        m_ = TRAIL_HT_RE.search(t)
        row[ix["hashtags_trailing"]] = len(HASHTAG_RE.findall(m_.group(0))) if m_ else 0
        row[ix["rt_post"]] = 1 if RT_RE.match(t) else 0
        row[ix["mentions_initial"]] = 1 if (t.lstrip().startswith("@") and not row[ix["rt_post"]]) else 0
        for sg_ in SENT_SPLIT.split(clean):
            sg_ = sg_.strip()
            if not sg_ or not WORD_RE.search(sg_):
                continue
            last = sg_[-1]
            row[st0 + (0 if last == "?" else 1 if last == "!" else 2 if last == "." else 3)] += 1
            first = next((ch for ch in sg_ if ch.isalpha()), "")
            if first:
                if first.islower():
                    row[ix["lower_sent_start"]] += 1
                elif first.isupper():
                    row[ix["cap_sent_start"]] += 1
        row[ix["chars"]] = len(t)
        row[ix["linebreaks"]] = t.count("\n")
        row[ix["emoji"]] = len(EMOJI_RE.findall(t))
        row[ix["urls"]] = len(URL_RE.findall(t))
        row[ix["hashtags"]] = len(HASHTAG_RE.findall(t))
        row[ix["mentions"]] = len(MENTION_RE.findall(t))
        row[ix["ellipses"]] = len(ELLIPSIS_RE.findall(clean))
        row[ix["letters"]] = sum(map(str.isalpha, clean))
        row[ix["upper"]] = sum(map(str.isupper, clean))
        for j, p in enumerate(PUNCT):
            row[p0 + j] = clean.count(p)
        segs = [WORD_RE.findall(s) for s in SENT_SPLIT.split(low)]
        toks, slens = [], []
        for sg in segs:
            if sg:
                toks.extend(sg)
                slens.append(len(sg))
                n_ = len(sg)
                row[sl0 + (0 if n_ <= 5 else 1 if n_ <= 10 else 2 if n_ <= 20 else 3 if n_ <= 30 else 4)] += 1
        row[ix["words"]] = len(toks)
        row[ix["sent_n"]] = len(slens)
        row[ix["sent_sum"]] = sum(slens)
        row[ix["sent_sumsq"]] = sum(x * x for x in slens)
        if toks:
            c = Counter(toks)
            syl = wch = cont = neg = nomz = ger = prmd = enf = poly = 0
            for w, n in c.items():
                i = mfw_index.get(w)
                if i is not None:
                    row[i] += n
                j_ = FW_INDEX.get(w)
                if j_ is not None:
                    row[fw0 + j_] += n
                for k_, st_ in enumerate(LEX2_SETS):
                    if w in st_:
                        row[lx20 + k_] += n
                L = len(w) - w.count("'")
                row[wl0 + min(L, WL_MAX) - 1] += n
                wch += L * n
                sy_ = syllables(w)
                syl += sy_ * n
                if sy_ >= 3:
                    poly += n
                cats = WORD2CATS.get(w)
                if cats:
                    for ci in cats:
                        row[lx0 + ci] += n
                if "n't" in w:
                    cont += n
                    neg += n
                elif "'" in w and not w.endswith("'s"):
                    cont += n
                elif w == "not":
                    neg += n
                if w.endswith(NOMZ_SUFFIX) and w not in NOMZ_STOP:
                    nomz += n
                if len(w) >= 10 and w.endswith(("ing", "ings")):
                    ger += n
                if w.endswith(("'ll", "'d")):
                    prmd += n
                if w in EN_FW:
                    enf += n
            row[ix["en_fw"]] = enf
            row[ix["word_chars"]] = wch
            row[ix["syllables"]] = syl
            row[ix["polysyl"]] = poly
            if len(toks) >= SEG_W:
                row[sg0:sg0 + 6] = segment_spectrum(toks)
            if len(toks) >= MTLD_MIN:
                row[ix["mtld_tokens2"]] = 2 * len(toks)
                row[ix["mtld_factors_milli"]] = int(round(1000 * mtld_factors(toks)))
            row[rl0], row[rl0 + 1], row[rl0 + 2], row[rl0 + 3] = cont, neg, nomz, ger
            row[lx0 + PRMD_CI] += prmd
            joined = " " + " ".join(toks) + " "
            for ci, ph in PHRASES:
                n = joined.count(ph)
                if n:
                    row[lx0 + ci] += n
            if len(toks) >= W:
                row[ix["mattr_ok"]] = 1
                ms[r], row[ix["mattr_windows"]] = mattr_sum(toks, W)
        row[o0] = len(ELONG_RE.findall(low))
        row[o0 + 1] = len(ALLCAPS_RE.findall(clean))
        row[o0 + 2] = len(REPP_RE.findall(clean))
        row[o0 + 3] = len(EMOTICON_RE.findall(clean))
        row[o0 + 4] = len(NUM_RE.findall(clean))
        row[l0] = len([b for b in PARA_RE.split(t) if b.strip()])
        row[l0 + 1] = len(BULLET_RE.findall(t))
        row[ix["all_lower_post"]] = 1 if (row[ix["letters"]] > 0 and row[ix["upper"]] == 0) else 0
        out[r, :] = row
        if k_cg:
            s = " ".join(low.split())
            keys = _tri_keys(s, G["amap"])
            if keys is not None:
                idx = sel_map[keys]
                idx = idx[idx >= 0]
                out[r, cg0:cg0 + k_cg] = np.bincount(idx, minlength=k_cg)
                out[r, ix["cg_total"]] = len(keys)
                tk = _typed_tri_keys(s, G["amap"], keys)
                if tk is not None:
                    out[r, ix["cga_total"]] = len(tk)
                    pos_ = np.searchsorted(ap_sorted, tk)
                    pos_c = np.minimum(pos_, len(ap_sorted) - 1)
                    hit = ap_sorted[pos_c] == tk
                    if hit.any():
                        out[r, cga0:cga0 + k_cg] = np.bincount(ap_col[pos_c[hit]], minlength=k_cg)
    return out, ms


# --- data ---
CACHE_PQ, CACHE_META = "stylo_cache_cols.parquet", "stylo_cache_cols.json"


def _src_sig():
    st = os.stat(IN_FILE)
    return {"path": os.path.abspath(IN_FILE), "size": st.st_size, "mtime": int(st.st_mtime)}


def load_rows(limit=None, use_cache=True):
    """Read the dataset columns once. Full reads are cached as parquet (next runs skip CSV parsing);
    --limit streams only the first rows instead of parsing the whole file."""
    import pyarrow as pa, pyarrow.csv as pacsv, pyarrow.parquet as pq
    t0 = time.time()
    if use_cache and os.path.exists(CACHE_PQ) and os.path.exists(CACHE_META):
        try:
            if json.load(open(CACHE_META)) == _src_sig():
                log("Reading cached columns (parquet) ...")
                df = pq.read_table(CACHE_PQ).to_pandas()
                if limit:
                    df = df.sample(n=min(limit, len(df)), random_state=0).reset_index(drop=True)
                    log(f"  random sample of {len(df):,} rows (seed 0) from the cache")
                log(f"  {len(df):,} rows, {df['text_id'].nunique():,} unique texts  [{time.time()-t0:.0f}s, from cache]")
                return df
        except Exception as e:
            log(f"  cache unusable ({e}); re-reading the CSV")

    log(f"Reading {IN_FILE} ...")
    ro = pacsv.ReadOptions(block_size=64 << 20)
    po = pacsv.ParseOptions(newlines_in_values=True)

    def read_tbl(cols):
        co = pacsv.ConvertOptions(include_columns=cols, strings_can_be_null=True)
        if limit:
            rd = pacsv.open_csv(IN_FILE, read_options=ro, parse_options=po, convert_options=co)
            batches, n = [], 0
            for b in rd:
                batches.append(b)
                n += b.num_rows
                if n >= limit:
                    break
            return pa.Table.from_batches(batches)
        return pacsv.read_csv(IN_FILE, read_options=ro, parse_options=po, convert_options=co)

    try:
        tbl = read_tbl(META_COLS + ["profile_id"])
    except (pa.ArrowInvalid, KeyError):
        log("  profile_id not found; author-level split-half will fall back to a post-level split")
        tbl = read_tbl(META_COLS)
    t1 = time.time()
    df = tbl.to_pandas()
    del tbl
    if limit:
        log(f"  --limit without a cache reads the FIRST {limit:,} rows only; the CSV is ordered, so this covers few audiences and platforms. "
            "Run the full job once (it writes the cache); after that --limit draws a random sample.")
    t2 = time.time()
    df.columns = [c.replace("\ufeff", "") for c in df.columns]
    if limit:
        df = df.head(limit).copy()
    df["post_text"] = df["post_text"].fillna("").astype(str)
    df["platform"] = df["platform"].str.lower().str.strip()
    for k in ["audience_type", "platform", "canonical_topic"]:
        df[k] = df[k].fillna("<NA>")
    df["text_id"] = df["post_text"].map(text_id)
    t3 = time.time()
    log(f"  {len(df):,} rows, {df['text_id'].nunique():,} unique texts  [csv parse {t1-t0:.0f}s, to pandas {t2-t1:.0f}s, clean+hash {t3-t2:.0f}s]")
    if use_cache and limit is None:
        try:
            pq.write_table(pa.Table.from_pandas(df, preserve_index=False), CACHE_PQ)
            json.dump(_src_sig(), open(CACHE_META, "w"))
            log(f"  cached columns to {CACHE_PQ} [{time.time()-t3:.0f}s]; later runs skip the CSV parse")
        except Exception as e:
            log(f"  could not write cache: {e}")
    return df


def run_pool(fn, chunks, workers, cfg=None):
    import multiprocessing as mp
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"),
                             initializer=_init, initargs=(cfg or {},)) as ex:
        return list(ex.map(fn, chunks))


def run_pool_into(fn, chunks, workers, cfg, counts_u, mattr_u):
    """Like run_pool for features_chunk, but each part is copied into the preallocated matrices as it arrives,
    so only one copy of the per-text counts ever exists."""
    import multiprocessing as mp
    r0 = 0
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"),
                             initializer=_init, initargs=(cfg or {},)) as ex:
        for M, ms in ex.map(fn, chunks):
            r1 = r0 + len(M)
            counts_u[r0:r1, :M.shape[1]] = M
            mattr_u[r0:r1] = ms
            r0 = r1
            del M, ms
    return r0


GC = {}


def group_codes(df, keys, cache=None):
    """Fast vectorised group coding (replaces slow MultiIndex factorisation on millions of rows).
    Returns (codes, key_frame); row i of key_frame holds the key values of group i."""
    cs = []
    for k in keys:
        if cache is not None and k in cache:
            cs.append(cache[k])
            continue
        col = df[k]
        if col.isna().any():
            col = col.fillna("<NA>")
        c, u = pd.factorize(col)
        cs.append((c.astype(np.int64), np.asarray(u)))
        if cache is not None:
            cache[k] = cs[-1]
    comb = cs[0][0].copy()
    for c, u in cs[1:]:
        comb = comb * len(u) + c
    uv, codes = np.unique(comb, return_inverse=True)
    cols, rem = {}, uv.copy()
    for (c, u), k in zip(reversed(cs), reversed(keys)):
        cols[k] = u[rem % len(u)]
        rem = rem // len(u)
    return codes.astype(np.int64), pd.DataFrame({k: cols[k] for k in keys})


def split_chunks(lst):
    return [lst[i:i + CHUNK] for i in range(0, len(lst), CHUNK)]


# --- pooling and rates ---
def pool(counts_u, mattr_u, row_u, codes, n_groups, block=64):
    """Exact group sums. counts_u: [unique, C] uint32, row_u: unique index per row, codes: group per row."""
    order = np.argsort(codes, kind="stable")
    sc = codes[order]
    starts = np.flatnonzero(np.r_[True, sc[1:] != sc[:-1]])
    present = sc[starts]
    ru = row_u[order]
    C = counts_u.shape[1]
    full = np.zeros((n_groups, C), dtype=np.float64)
    for c0 in range(0, C, block):
        sub = counts_u[ru, c0:c0 + block]
        full[present, c0:c0 + block] = np.add.reduceat(sub, starts, axis=0, dtype=np.uint64).astype(np.float64)
        del sub
    ms = np.zeros(n_groups)
    ms[present] = np.add.reduceat(mattr_u[ru], starts)
    return full, ms, np.bincount(codes, minlength=n_groups)


def family_rates(P, ms, n_posts, ix, mfw, k_cg, tri_names):
    """P: [G, C] float counts (groups, or single posts with n_posts=1). Returns {family: (matrix, names)}."""
    with np.errstate(divide="ignore", invalid="ignore"):
        words = np.maximum(P[:, ix["words"]], 1)
        chars = np.maximum(P[:, ix["chars"]], 1)
        npost = np.maximum(n_posts, 1)
        sl = lambda a, b: slice(ix[a], ix[b] + 1)
        fam = {}
        fam["mfw"] = (P[:, sl(f"w_{mfw[0]}", f"w_{mfw[-1]}")] / words[:, None], [f"the word '{w}'" for w in mfw])
        wl = P[:, sl("wl_1", f"wl_{WL_MAX}")] / words[:, None]
        wl_names = [f"{i}-letter words" for i in range(1, WL_MAX)] + [f"{WL_MAX}+-letter words"]
        fam["wordlen"] = (np.column_stack([wl, P[:, ix["word_chars"]] / words]), wl_names + ["average word length"])
        fam["punct"] = (P[:, sl("p_period", "p_asterisk")] / chars[:, None] * 1000, PUNCT_NAMES)
        lx = P[:, sl("lx_" + LEX_ORDER[0], "lx_" + RULE_KEYS[-1])]
        fam["lex"] = (lx / words[:, None] * 1000, LEX_NAMES + RULE_NAMES)
        fam["orth"] = (P[:, sl(ORTH[0], ORTH[-1])] / words[:, None] * 1000, ORTH_NAMES)
        fam["layout"] = (P[:, sl(LAYOUT[0], LAYOUT[-1])] / npost[:, None], LAYOUT_NAMES)
        sn = np.maximum(P[:, ix["sent_n"]], 1)
        mean_s = P[:, ix["sent_sum"]] / sn
        sd_s = np.sqrt(np.maximum(P[:, ix["sent_sumsq"]] / sn - mean_s ** 2, 0))
        fam["sent"] = (np.column_stack([mean_s, sd_s, P[:, ix["sent_n"]] / npost]),
                       ["mean sentence length", "variation in sentence length", "sentences per post"])
        spw = P[:, ix["syllables"]] / words
        fre = 206.835 - 1.015 * mean_s - 84.6 * spw
        fkgl = 0.39 * mean_s + 11.8 * spw - 15.59
        fam["readability"] = (np.column_stack([fre, fkgl, spw]), ["Flesch reading ease", "Flesch-Kincaid grade", "syllables per word"])
        win = P[:, ix["mattr_windows"]]
        mattr = np.where(win > 0, ms / np.maximum(win, 1), np.nan)
        fam["diversity"] = (np.column_stack([mattr, P[:, ix["mattr_ok"]] / npost]),
                            ["lexical diversity (MATTR)", "share of posts long enough for MATTR"])
        letters = np.maximum(P[:, ix["letters"]], 1)
        fam["habit"] = (np.column_stack([
            P[:, ix["upper"]] / letters, P[:, ix["emoji"]] / words * 1000, P[:, ix["urls"]] / words * 1000,
            P[:, ix["hashtags"]] / words * 1000, P[:, ix["mentions"]] / words * 1000,
            P[:, ix["linebreaks"]] / words * 1000, P[:, ix["ellipses"]] / words * 1000, P[:, ix["words"]] / npost]),
            ["uppercase letters", "emoji", "URLs", "hashtags", "@-mentions", "line breaks", "ellipses", "post length (words)"])
        if k_cg:
            fam["chargram"] = (P[:, sl("cg_0", f"cg_{k_cg-1}")] / np.maximum(P[:, ix["cg_total"]], 1)[:, None], tri_names)
        # --- expansion families ---
        fam["fw"] = (P[:, sl("fw_" + KOPPEL_FW[0], "fw_" + KOPPEL_FW[-1])] / words[:, None] * 1000, [f"the function word '{w}'" for w in KOPPEL_FW])
        lt = P[:, sl("lt_a", "lt_z")]
        fam["letter"] = (lt / np.maximum(lt.sum(1), 1)[:, None], [f"the letter '{c}'" for c in ascii_lowercase])
        lx2 = P[:, sl("lx2_" + LEX2_KEYS[0], "lx2_" + LEX2_KEYS[-1])] / words[:, None] * 1000
        ba = P[:, ix["lx2_british"]] + P[:, ix["lx2_american"]]
        british_share = np.where(ba > 0, P[:, ix["lx2_british"]] / np.maximum(ba, 1), np.nan)
        fam["lex2"] = (np.column_stack([lx2[:, :6], british_share]),
                       ["netspeak and abbreviations", "swear words", "assent words (yes, okay)", "filler words (um, like)",
                        "number substitutions (2day, gr8)", "misspellings (Writeprints list)", "share of British spellings"])
        fam["orth"] = (np.column_stack([fam["orth"][0], P[:, ix["digits"]] / chars * 1000, P[:, ix["all_lower_post"]] / npost,
                                        P[:, ix["titlecase_words"]] / words * 1000]),
                       fam["orth"][1] + ["digits", "share of all-lowercase posts", "capitalised words"])
        st = P[:, sl(SENT_TYPES[0], SENT_TYPES[-1])] / sn[:, None]
        slb = P[:, sl(SL_KEYS[0], SL_KEYS[-1])] / sn[:, None]
        fam["sent"] = (np.column_stack([fam["sent"][0], st, slb, P[:, ix["lower_sent_start"]] / sn]),
                       fam["sent"][1] + ["questions (share of sentences)", "exclamations (share of sentences)", "sentences ending in a period",
                                         "sentences with no terminal punctuation"] + SL_NAMES + ["sentences starting in lowercase"])
        fog = 0.4 * (mean_s + 100 * P[:, ix["polysyl"]] / words)
        ari = 4.71 * P[:, ix["word_chars"]] / words + 0.5 * mean_s - 21.43
        fam["readability"] = (np.column_stack([fam["readability"][0], fog, ari, P[:, ix["polysyl"]] / words * 1000]),
                              fam["readability"][1] + ["Gunning Fog index", "Automated Readability Index", "polysyllabic words (3+ syllables)"])
        segn = P[:, ix["seg_n"]]
        sgn = np.maximum(segn, 1)
        V, V1, V2, S2 = P[:, ix["seg_V"]] / sgn, P[:, ix["seg_V1"]] / sgn, P[:, ix["seg_V2"]] / sgn, P[:, ix["seg_S2"]] / sgn
        has = segn > 0
        W_ = float(SEG_W)
        ttr = np.where(has, V / W_, np.nan)
        hapax = np.where(has, V1 / np.maximum(V, 1), np.nan)
        sichel = np.where(has, V2 / np.maximum(V, 1), np.nan)
        yule = np.where(has, 1e4 * (S2 - W_) / W_ ** 2, np.nan)
        simpson = np.where(has, (S2 - W_) / (W_ * (W_ - 1)), np.nan)
        honore = np.where(has, 100 * np.log(W_) / np.maximum(1 - V1 / np.maximum(V, 1), 1e-6), np.nan)
        brunet = np.where(has, W_ ** (np.maximum(V, 1) ** -0.165), np.nan)
        ent = np.where(has, P[:, ix["seg_H_milli"]] / sgn / 1000, np.nan)
        mt = P[:, ix["mtld_tokens2"]]
        mtld = np.where(mt > 0, mt / np.maximum(P[:, ix["mtld_factors_milli"]] / 1000, 1e-6), np.nan)
        fam["richness"] = (np.column_stack([ttr, hapax, sichel, yule, simpson, honore, brunet, ent, mtld]),
                           [f"type-token ratio ({SEG_W}-word segments)", f"hapax legomena share ({SEG_W}-word segments)", f"Sichel's S, dis legomena share ({SEG_W}-word segments)",
                            f"Yule's K ({SEG_W}-word segments)", f"Simpson's D ({SEG_W}-word segments)", f"Honore's R ({SEG_W}-word segments)",
                            f"Brunet's W ({SEG_W}-word segments)", f"word entropy ({SEG_W}-word segments)", "MTLD"])
        ht = P[:, ix["hashtags"]]
        fam["habit"] = (np.column_stack([fam["habit"][0], np.where(ht > 0, P[:, ix["hashtags_trailing"]] / np.maximum(ht, 1), np.nan),
                                         P[:, ix["mentions_initial"]] / npost, P[:, ix["rt_post"]] / npost]),
                        fam["habit"][1] + ["share of hashtags in a trailing block", "posts opening with an @-mention", "retweets (posts starting RT @)"])
        if k_cg and "cga_0" in ix:
            fam["chargram_ap"] = (P[:, sl("cga_0", f"cga_{k_cg-1}")] / np.maximum(P[:, ix["cga_total"]], 1)[:, None], G_AP_NAMES[:k_cg])
        if "pos:tokens" in ix:
            tok = np.maximum(P[:, ix["pos:tokens"]], 1)
            up = {u: P[:, ix[f"pos:upos_{u}"]] for u in POS_UPOS}
            upos_keep = [u for u in POS_UPOS if u not in ("PUNCT", "SYM", "X")]
            ptb = [c for c in POS_COLS if c.startswith("tag_")]
            fam["pos"] = (np.column_stack([up[u] / tok * 1000 for u in upos_keep] + [P[:, ix["pos:" + c]] / tok * 1000 for c in ptb]),
                          [POS_UPOS_NAMES[u] for u in upos_keep] + [f"tag {c[4:].replace('S', '$') if c in ('tag_PRPS', 'tag_WPS') else c[4:]}" for c in ptb])
            bgt = np.maximum(P[:, ix["pos:bg_total"]], 1)
            fam["posbg"] = (np.column_stack([P[:, ix["pos:" + c]] / bgt for c in POS_BG_COLS]),
                            [f"POS bigram {c[3:].replace('_', ' ')}" for c in POS_BG_COLS])
            g = lambda k: P[:, ix["pos:" + k]]
            gram_keys = ["articles", "nominalizations_tag", "passives", "agentless_passives", "by_passives", "past_tense", "perfect_aspect",
                         "progressive_aspect", "participial_clauses", "that_clauses", "that_deletion", "wh_relatives", "to_clauses",
                         "subordinate_clauses", "attributive_adj", "predicative_adj", "clausal_coord", "phrasal_coord", "stranded_prep",
                         "split_infinitives", "imperatives", "interjections", "pron_i", "pron_we", "pron_you", "pron_he", "pron_she", "pron_they", "pron_it"]
            sp = np.maximum(g("sents_parsed"), 1)
            noun = (up["NOUN"] + up["PROPN"]) / tok * 100; adj = up["ADJ"] / tok * 100; prep = up["ADP"] / tok * 100
            art = g("articles") / tok * 100; pron = up["PRON"] / tok * 100; verb = (up["VERB"] + up["AUX"]) / tok * 100
            adv = up["ADV"] / tok * 100; intj = up["INTJ"] / tok * 100
            fscore = (noun + adj + prep + art - pron - verb - adv - intj + 100) / 2
            fam["grammar"] = (np.column_stack([g(k) / tok * 1000 for k in gram_keys] +
                                              [g("content_words") / tok, fscore, g("dep_distance_sum") / np.maximum(g("dep_arcs"), 1),
                                               g("tree_depth_sum") / sp, tok / sp, g("subordinate_clauses") / sp]),
                              [GRAM_NAMES[k] for k in gram_keys] + ["lexical density (content-word share)", "formality F-score (Heylighen-Dewaele)",
                                                                    "mean dependency distance", "mean parse-tree depth", "tokens per parsed sentence", "subordinate clauses per sentence"])
    return fam


G_AP_NAMES = []
POS_COLS, POS_BG_COLS, POS_UPOS = [], [], []
POS_UPOS_NAMES = {"ADJ": "adjectives", "ADP": "prepositions (tagged)", "ADV": "adverbs", "AUX": "auxiliary verbs", "CCONJ": "coordinating conjunctions",
                  "DET": "determiners", "INTJ": "interjections (tagged)", "NOUN": "common nouns", "NUM": "numerals (tagged)", "PART": "particles",
                  "PRON": "pronouns (tagged)", "PROPN": "proper nouns", "SCONJ": "subordinating conjunctions", "VERB": "lexical verbs"}
GRAM_NAMES = {"articles": "articles (the, a, an)", "nominalizations_tag": "nominalisations (tagged nouns in -tion, -ment, -ness, -ity)",
              "passives": "passive constructions", "agentless_passives": "agentless passives", "by_passives": "by-passives", "past_tense": "past tense verbs",
              "perfect_aspect": "perfect aspect (have + participle)", "progressive_aspect": "progressive aspect (be + -ing)",
              "participial_clauses": "participial clauses", "that_clauses": "that-complement clauses", "that_deletion": "that-deletion (complement clause without 'that')",
              "wh_relatives": "WH relative clauses", "to_clauses": "to-infinitive clauses", "subordinate_clauses": "subordinate clauses",
              "attributive_adj": "attributive adjectives", "predicative_adj": "predicative adjectives", "clausal_coord": "clausal coordination (and joining clauses)",
              "phrasal_coord": "phrasal coordination (and joining phrases)", "stranded_prep": "stranded prepositions", "split_infinitives": "split infinitives",
              "imperatives": "imperatives", "interjections": "interjections", "pron_i": "first person singular (I, me, my)", "pron_we": "first person plural (we, us, our)",
              "pron_you": "second person (you, your)", "pron_he": "he, him, his", "pron_she": "she, her, hers", "pron_they": "they, them, their", "pron_it": "it, its"}


POS_PATH, POS_META = "stylo_pos_unique.parquet", "stylo_pos_meta.json"


def pos_layout():
    """Read the syntactic layer's metadata and choose the POS_BG_K most frequent bigrams (one streaming pass over the
    bigram columns). Returns the column names that will be attached, and the per-text bigram totals."""
    global POS_COLS, POS_BG_COLS, POS_UPOS
    import pyarrow.parquet as pq
    meta = json.load(open(POS_META))
    pf = pq.ParquetFile(POS_PATH)
    bg_cols = [c for c in meta["columns"] if c.startswith("bg_")]
    other = [c for c in meta["columns"] if not c.startswith("bg_")]
    colsum = np.zeros(len(bg_cols), dtype=np.int64)
    bg_tot = []
    for b in pf.iter_batches(batch_size=250_000, columns=bg_cols):
        M = np.column_stack([b.column(i).to_numpy() for i in range(b.num_columns)]).astype(np.int64)
        colsum += M.sum(0)
        bg_tot.append(M.sum(1).astype(np.uint32))
        del M
    top = np.argsort(-colsum, kind="stable")[:POS_BG_K]
    POS_BG_COLS = [bg_cols[i] for i in top]
    POS_UPOS = meta["upos"]
    POS_COLS = other + POS_BG_COLS + ["bg_total"]
    return ["pos:" + c for c in POS_COLS], np.concatenate(bg_tot), meta


def pos_fill(counts_u, c0, text_ids, bg_tot, meta):
    """Fill columns c0: of the preallocated matrix with the POS counts, matched by text_id, in row batches."""
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(POS_PATH)
    other = [c for c in POS_COLS if not c.startswith("bg_") and c != "bg_total"]
    want = other + POS_BG_COLS
    lookup = pd.Index(text_ids)
    r0, hit = 0, 0
    for b in pf.iter_batches(batch_size=250_000, columns=["text_id"] + want):
        ids = b.column(0).to_numpy(zero_copy_only=False)
        idx = lookup.get_indexer(ids)
        ok = idx >= 0
        M = np.column_stack([b.column(i + 1).to_numpy() for i in range(len(want))] + [bg_tot[r0:r0 + len(ids)]]).astype(np.uint32)
        counts_u[idx[ok], c0:c0 + M.shape[1]] = M[ok]
        hit += int(ok.sum()); r0 += len(ids)
        del M
    missing = len(text_ids) - hit
    if missing > 0:
        log(f"  WARNING: {missing:,} unique texts have no row in {POS_PATH}; their POS counts are zero")
    log(f"  attached POS layer: {len(POS_COLS)} columns ({meta['model']}, {meta['tokens']:,} tokens); bigrams kept: {', '.join(c[3:] for c in POS_BG_COLS[:8])} ...")


def stack_families(fam):
    names, fams, mats = [], [], []
    for f in FAMILIES:
        if f in fam:
            m, n = fam[f]
            mats.append(m)
            names += n
            fams += [f] * len(n)
    return np.hstack(mats), names, np.array(fams)


def zmat(X, mask):
    if not np.any(mask):
        return np.zeros(X.shape, dtype=np.float64)
    mu = np.nanmean(X[mask], axis=0)
    sd = np.nanstd(X[mask], axis=0)
    sd[~np.isfinite(sd) | (sd == 0)] = 1.0
    Z = (X - mu) / sd
    return np.nan_to_num(Z, nan=0.0, posinf=0.0, neginf=0.0)


def jsd(p, q):
    p, q = p / p.sum(), q / q.sum()
    m = 0.5 * (p + q)
    def kl(a, b):
        k = a > 0
        return float((a[k] * np.log2(a[k] / b[k])).sum())
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


# --- renderings ---
def render_profile(aud, plat, z, names, ok, n_posts, k=12, thr=0.5):
    idx = [i for i in np.argsort(-np.abs(z)) if ok[i]]
    hi = [i for i in idx if z[i] >= thr][:k]
    lo = [i for i in idx if z[i] <= -thr][:k]
    s = f"Writing style of {aud} posts on {plat} (n={n_posts}), relative to the average audience-platform profile."
    if hi:
        s += " More than average: " + "; ".join(f"{names[i]} ({z[i]:+.1f})" for i in hi) + "."
    if lo:
        s += " Less than average: " + "; ".join(f"{names[i]} ({z[i]:+.1f})" for i in lo) + "."
    return s


def render_contrast(aud, src, tgt, dz, names, ok, k=12, thr=0.5):
    idx = [i for i in np.argsort(-np.abs(dz)) if ok[i]]
    up = [names[i] for i in idx if dz[i] >= thr][:k]
    dn = [names[i] for i in idx if dz[i] <= -thr][:k]
    s = f"To move {aud} writing from {src} to {tgt}:"
    if up:
        s += " increase " + ", ".join(up) + ";"
    if dn:
        s += " reduce " + ", ".join(dn) + "."
    return s



# --- content-light renderings (for prompts) ---
LIGHT_FAMS = ["punct", "lex", "lex2", "orth", "layout", "sent", "readability", "diversity", "habit", "grammar"]
LIGHT_EXTRA = {"average word length", "MTLD", f"Yule's K ({SEG_W}-word segments)", f"hapax legomena share ({SEG_W}-word segments)"}
LIGHT_DROP = {"share of posts long enough for MATTR", "Flesch-Kincaid grade", "Gunning Fog index", "Automated Readability Index",
              "polysyllabic words (3+ syllables)", "sentences ending in a period", "tokens per parsed sentence", "lexical diversity (MATTR)",
              "nominalizations (-tion, -ment, -ness, -ity)"}      # the tagged version is rendered instead
PLAT_LABEL = {"linkedin": "LinkedIn", "reddit": "Reddit", "quora": "Quora", "twitter": "X (Twitter)"}
PHRASES_UP_DOWN = {
    "average word length": ("longer words", "shorter words"),
    "mean sentence length": ("longer sentences", "shorter sentences"),
    "variation in sentence length": ("more varied sentence lengths", "more uniform sentence lengths"),
    "sentences per post": ("more sentences per post", "fewer sentences per post"),
    "Flesch reading ease": ("easier-to-read text", "harder-to-read text"),
    "Flesch-Kincaid grade": ("a higher reading grade level", "a lower reading grade level"),
    "syllables per word": ("more syllables per word", "fewer syllables per word"),
    "lexical diversity (MATTR)": ("a more varied vocabulary", "a less varied vocabulary"),
    "post length (words)": ("longer posts", "shorter posts"),
    "paragraphs per post": ("more paragraphs", "fewer paragraphs"),
    "bullet lines per post": ("more bullet lines", "fewer bullet lines"),
    "uppercase letters": ("more capital letters", "fewer capital letters"),
    "share of British spellings": ("more British spellings", "more American spellings"),
    "share of all-lowercase posts": ("more all-lowercase posts", "fewer all-lowercase posts"),
    "questions (share of sentences)": ("more questions", "fewer questions"),
    "exclamations (share of sentences)": ("more exclamations", "fewer exclamations"),
    "sentences with no terminal punctuation": ("more sentences left unpunctuated", "fewer sentences left unpunctuated"),
    "sentences starting in lowercase": ("more sentences starting in lowercase", "fewer sentences starting in lowercase"),
    "MTLD": ("a more varied vocabulary (MTLD)", "a less varied vocabulary (MTLD)"),
    f"Yule's K ({SEG_W}-word segments)": ("more word repetition (Yule's K)", "less word repetition (Yule's K)"),
    f"hapax legomena share ({SEG_W}-word segments)": ("more one-off words", "fewer one-off words"),
    "share of hashtags in a trailing block": ("more hashtags grouped at the end", "more hashtags inline"),
    "posts opening with an @-mention": ("more posts opening with an @-mention", "fewer posts opening with an @-mention"),
    "retweets (posts starting RT @)": ("more retweets", "fewer retweets"),
    "lexical density (content-word share)": ("denser, more content-word text", "sparser, more function-word text"),
    "formality F-score (Heylighen-Dewaele)": ("more formal (F-score)", "less formal (F-score)"),
    "mean dependency distance": ("longer dependency distances", "shorter dependency distances"),
    "mean parse-tree depth": ("deeper sentence structure", "flatter sentence structure"),
    "subordinate clauses per sentence": ("more subordinate clauses per sentence", "fewer subordinate clauses per sentence"),
}


def light_mask(names, fams):
    names = np.asarray(names)
    return (np.isin(fams, LIGHT_FAMS) | np.isin(names, list(LIGHT_EXTRA))) & ~np.isin(names, list(LIGHT_DROP))


def light_phrase(name, z):
    a = abs(z)
    if name in PHRASES_UP_DOWN:
        text = PHRASES_UP_DOWN[name][0 if z > 0 else 1]
        adverb = "markedly " if a >= 2 else ("slightly " if a < 1 else "")
        return f"{adverb}{text} ({z:+.1f})"
    base = re.sub(r"\s*\(.*?\)\s*$", "", name)
    less = "fewer" if base.endswith("s") and not base.endswith("ss") else "less"
    big_more = "many more" if less == "fewer" else "much more"
    mag = big_more if (z > 0 and a >= 2) else "more" if (z > 0 and a >= 1) else "slightly more" if z > 0 else \
          f"far {less}" if a >= 2 else less if a >= 1 else f"slightly {less}"
    return f"{mag} {name} ({z:+.1f})"


UNIT_BY_FAMILY = {"punct": " per 1000 characters", "lex": " per 1000 words", "lex2": " per 1000 words", "orth": " per 1000 words",
                  "habit": " per 1000 words", "grammar": " per 1000 tokens", "pos": " per 1000 tokens", "fw": " per 1000 words"}
UNITLESS = {"uppercase letters", "post length (words)", "share of hashtags in a trailing block", "posts opening with an @-mention", "retweets (posts starting RT @)",
            "share of British spellings", "share of all-lowercase posts", "digits", "lexical density (content-word share)", "formality F-score (Heylighen-Dewaele)",
            "mean dependency distance", "mean parse-tree depth", "tokens per parsed sentence", "subordinate clauses per sentence", "average word length"}


def feature_units(names, fams):
    u = []
    for n_, f_ in zip(names, fams):
        u.append("" if (n_ in UNITLESS or "share" in n_) else UNIT_BY_FAMILY.get(f_, ""))
    return u


def _fmt(v):
    return "nan" if not np.isfinite(v) else (f"{v:.3g}" if abs(v) < 1000 else f"{v:,.0f}")


def light_phrase_raw(name, z, raw, ref, unit):
    base = light_phrase(name, z)
    if raw is None:
        return base
    zs = f"{z:+.1f}"
    assert base.endswith(f"({zs})")
    return base[:-(len(zs) + 2)] + f"({_fmt(raw)} vs {_fmt(ref)}{unit}; z {zs})"


def render_light_profile(head, z, names, mask, k=12, thr=0.5, raw=None, ref=None, units=None, stable=None):
    sel = mask if stable is None else (mask & np.asarray(stable))
    idx = [i for i in np.argsort(-np.abs(z)) if sel[i] and abs(z[i]) >= thr][:k]
    if not idx:
        return head + " No content-light feature differs reliably by more than half a standard deviation."
    return head + " " + "; ".join(light_phrase_raw(names[i], z[i], None if raw is None else raw[i], None if ref is None else ref[i], units[i] if units else "") for i in idx) + "."


def render_light_contrast(aud, src, tgt, dz, names, mask, k=12, thr=0.5, raw=None, ref=None, units=None, stable=None):
    sel = mask if stable is None else (mask & np.asarray(stable))
    idx = [i for i in np.argsort(-np.abs(dz)) if sel[i] and abs(dz[i]) >= thr][:k]
    gate = " (only differences whose author-bootstrap CIs do not overlap)" if stable is not None else ""
    head = f"To move {aud} writing from {PLAT_LABEL.get(src, src)} to {PLAT_LABEL.get(tgt, tgt)}{gate}, use:"
    if not idx:
        return head + " no content-light feature changes reliably by more than half a standard deviation."
    return head + " " + "; ".join(light_phrase_raw(names[i], dz[i], None if raw is None else raw[i], None if ref is None else ref[i], units[i] if units else "") for i in idx) + "."


# --- checks ---
def _acc_job(F, t, mask=None):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split
    if mask is not None:
        F, t = F[mask], t[mask]
    Ftr, Fte, ytr, yte = train_test_split(F, t, test_size=0.25, random_state=0, stratify=t)
    return LogisticRegression(max_iter=1500).fit(Ftr, ytr).score(Fte, yte)


def checks(counts_u, mattr_u, df, ix, mfw, k_cg, tri_names, lines, n_diag):
    from sklearn.linear_model import LogisticRegression
    from sklearn.decomposition import PCA
    from sklearn.model_selection import train_test_split
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    s = df.sample(min(n_diag, len(df)), random_state=0)
    ru = s["u"].values
    P = counts_u[ru].astype(np.float64)
    fam = family_rates(P, mattr_u[ru], np.ones(len(ru)), ix, mfw, k_cg, tri_names)
    y = s["platform"].astype(str).to_numpy()
    topic = s["canonical_topic"].astype(str).to_numpy()
    top50 = set(pd.Series(topic).value_counts().head(50).index)
    mt = np.array([t in top50 for t in topic])
    L = np.log1p(P[:, [ix["chars"], ix["words"]]])

    def std(X):
        X = np.where(np.isfinite(X), X, np.nan)
        X = np.where(np.isnan(X), np.nanmean(X, axis=0), X)
        sd = X.std(0); sd[sd == 0] = 1
        return (X - X.mean(0)) / sd

    def acc(F, t, mask=None):
        if mask is not None:
            F, t = F[mask], t[mask]
        Ftr, Fte, ytr, yte = train_test_split(F, t, test_size=0.25, random_state=0, stratify=t)
        return LogisticRegression(max_iter=1500).fit(Ftr, ytr).score(Fte, yte)

    base_p = pd.Series(y).value_counts(normalize=True).max()
    base_t = pd.Series(topic[mt]).value_counts(normalize=True).max()
    lines += [f"FAMILY ABLATION on a {len(ru):,}-post diagnostic sample (held-out 25%, logistic regression, per-post rates)",
              f"  majority baselines: platform {base_p:.3f} | topic (50 most frequent) {base_t:.3f}",
              f"  {'family':<12}{'features':>9}  {'platform acc':>13}  {'topic acc':>10}"]
    from joblib import Parallel, delayed
    mats = {f: std(fam[f][0]) for f in FAMILIES if f in fam}
    allx = np.hstack(list(mats.values()))
    Ls = std(L)
    wc = P[:, ix["words"]]
    bins = [(0, 10), (10, 30), (30, 80), (80, 200), (200, 10**9)]
    jobs = []
    for f, M in mats.items():
        jobs += [((f, "platform"), M, y, None), ((f, "topic"), M, topic, mt)]
    jobs += [(("all", "platform"), allx, y, None), (("all", "topic"), allx, topic, mt),
             (("length only", "platform"), Ls, y, None), (("length only", "topic"), Ls, topic, mt),
             (("all+length", "platform"), np.hstack([allx, Ls]), y, None)]
    bin_masks = {}
    for lo, hi in bins:
        m = (wc >= lo) & (wc < hi)
        if m.sum() >= 2000 and len(set(y[m])) >= 2:
            bin_masks[(lo, hi)] = m
            jobs.append((("bin", (lo, hi)), allx, y, m))
    log(f"  running {len(jobs)} classifiers in parallel ...")
    res = dict(zip([j[0] for j in jobs], Parallel(n_jobs=-1)(delayed(_acc_job)(F, t, m) for _, F, t, m in jobs)))
    for f, M in mats.items():
        lines.append(f"  {f:<12}{M.shape[1]:>9}  {res[(f, 'platform')]:>13.3f}  {res[(f, 'topic')]:>10.3f}")
    lines += [f"  {'all':<12}{allx.shape[1]:>9}  {res[('all', 'platform')]:>13.3f}  {res[('all', 'topic')]:>10.3f}",
              f"  {'length only':<12}{Ls.shape[1]:>9}  {res[('length only', 'platform')]:>13.3f}  {res[('length only', 'topic')]:>10.3f}",
              f"  {'all+length':<12}{allx.shape[1]+2:>9}  {res[('all+length', 'platform')]:>13.3f}", ""]
    lines.append("PLATFORM SEPARABILITY WITHIN WORD-COUNT BINS (all families; majority baseline in brackets)")
    for lo, hi in bins:
        m = (wc >= lo) & (wc < hi)
        label = f"{lo}-{hi if hi < 10**9 else 'inf'}"
        if (lo, hi) not in bin_masks:
            lines.append(f"  {label:<9} n={int(m.sum()):,}  skipped"); continue
        lines.append(f"  {label:<9} n={int(m.sum()):>7,}  acc={res[('bin', (lo, hi))]:.3f}  [{pd.Series(y[m]).value_counts(normalize=True).max():.3f}]")
    lines.append("")
    pca = PCA(2, random_state=0).fit(allx[:50_000])
    Q = pca.transform(allx[:50_000])
    fig, ax = plt.subplots(figsize=(8, 7))
    for p in PLATFORMS:
        m = y[:50_000] == p
        ax.scatter(Q[m, 0], Q[m, 1], s=2, alpha=0.3, label=f"{p} (n={int(m.sum()):,})")
    ax.legend(markerscale=6); ax.set_title("All stylometric families, per-post PCA(2), by platform (50k posts)")
    fig.savefig("stylo_plot_posts.png", dpi=130, bbox_inches="tight"); plt.close(fig)



# --- variance partitioning and within-group homogeneity ---
def effect_sizes(N, S, Q, n_unw=None):
    """One-way effect sizes per feature from group moments. N, S, Q: [groups, features] (weighted) counts,
    sums and sums of squares. Returns eta^2 and the bias-corrected epsilon^2 (clipped to [0, 1]).
    n_unw: unweighted counts, used for the degrees of freedom when N is a weight total."""
    with np.errstate(divide="ignore", invalid="ignore"):
        Nt, St, Qt = N.sum(0), S.sum(0), Q.sum(0)
        sst = Qt - St ** 2 / Nt
        ssb = np.where(N > 0, S ** 2 / np.where(N > 0, N, 1), 0.0).sum(0) - St ** 2 / Nt
        nu = N if n_unw is None else n_unw
        n, k = nu.sum(0), (nu > 0).sum(0)
        msw = (sst - ssb) / np.maximum(n - k, 1)
        eta = ssb / sst
        eps = (ssb - (k - 1) * msw) / sst
    return np.nan_to_num(np.clip(eta, 0, 1)), np.nan_to_num(np.clip(eps, 0, 1))


def moments_pass(counts_u, mattr_u, row_u, groupings, ix, mfw, k_cg, tri_names, block=100_000):
    """Per-post feature moments for every grouping: valid counts, sums and sums of squares of the
    per-post feature values. Posts with no words are excluded."""
    from scipy import sparse
    n = len(row_u)
    acc, names, fams = None, None, None
    for r0 in range(0, n, block):
        r1 = min(r0 + block, n)
        u = row_u[r0:r1]
        P = counts_u[u].astype(np.float64)
        fam = family_rates(P, mattr_u[u], np.ones(len(u)), ix, mfw, k_cg, tri_names)
        X, names, fams = stack_families(fam)
        valid = np.isfinite(X) & (P[:, ix["words"]] > 0)[:, None]
        X0 = np.where(valid, X, 0.0)
        V = valid.astype(np.float64)
        X2 = X0 * X0
        if acc is None:
            acc = {g: [np.zeros((ng, X.shape[1])) for _ in range(3)] for g, (_, ng) in groupings.items()}
        for g, (codes, ng) in groupings.items():
            c = codes[r0:r1]
            ind = sparse.csr_matrix((np.ones(len(c)), (c, np.arange(len(c)))), shape=(ng, len(c)))
            acc[g][0] += ind @ V
            acc[g][1] += ind @ X0
            acc[g][2] += ind @ X2
    return acc, np.array(names), np.array(fams)


def cell_moments(X, w, valid, codes, ng):
    from scipy import sparse
    ind = sparse.csr_matrix((np.ones(len(codes)), (codes, np.arange(len(codes)))), shape=(ng, len(codes)))
    X0 = np.where(valid, X, 0.0)
    wv = valid * w[:, None]
    return ind @ wv, ind @ (X0 * wv), ind @ (X0 * X0 * wv), ind @ valid.astype(np.float64)


def variance_frame(mom, names, fams, scope, weighted=False):
    out = pd.DataFrame({"scope": scope, "feature": names, "family": fams})
    for g, m in mom.items():
        N, S, Q = m[:3]
        eta, eps = effect_sizes(N, S, Q, m[3] if weighted else None)
        out[f"eta2_{g}"], out[f"eps2_{g}"] = eta, eps
    e = lambda g: out[f"eps2_{g}"].values
    out["inc_audience_given_platform"] = np.maximum(e("audience_platform") - e("platform"), 0)
    out["inc_topic_given_platform"] = np.maximum(e("topic_platform") - e("platform"), 0)
    if "eps2_cell" in out:
        out["inc_cell_beyond_pairs"] = np.maximum(e("cell") - np.maximum(e("audience_platform"), e("topic_platform")), 0)
    return out


def variance_lines(vf, scope_label):
    cols = [c for c in ["eps2_platform", "eps2_audience", "eps2_topic", "inc_audience_given_platform",
                        "inc_topic_given_platform", "inc_cell_beyond_pairs"] if c in vf]
    heads = {"eps2_platform": "platform", "eps2_audience": "audience", "eps2_topic": "topic",
             "inc_audience_given_platform": "+aud|plat", "inc_topic_given_platform": "+topic|plat",
             "inc_cell_beyond_pairs": "+cell|pairs"}
    lines = [f"VARIANCE PARTITIONING ({scope_label}); bias-corrected epsilon^2, mean over the features of each family",
             "  " + f"{'family':<12}{'n':>5}" + "".join(f"{heads[c]:>13}" for c in cols)]
    for f in FAMILIES:
        sub = vf[vf["family"] == f]
        if len(sub):
            lines.append("  " + f"{f:<12}{len(sub):>5}" + "".join(f"{sub[c].mean():>13.4f}" for c in cols))
    ok = vf[vf["family"].isin(RENDER_FAMILIES)]
    for c, lab in [("eps2_platform", "platform"), ("inc_audience_given_platform", "audience beyond platform"),
                   ("inc_topic_given_platform", "topic beyond platform")]:
        top = ok.sort_values(c, ascending=False).head(8)
        lines.append(f"  top features, {lab}: " + "; ".join(f"{r.feature} ({getattr(r, c):.3f})" for r in top.itertuples()))
    return lines + [""]


def make_halves(df, split):
    if split == "author" and "profile_id" in df.columns and df["profile_id"].notna().mean() > 0.9:
        h = pd.util.hash_pandas_object(df["profile_id"].astype(str), index=False).values % 2
        return h.astype(np.int64), "author-level (halves share no authors)"
    rng = np.random.RandomState(0)
    return rng.randint(0, 2, len(df)).astype(np.int64), "post-level (halves may share authors)"


def half_profiles(counts_u, mattr_u, row_u, codes, ng, half, ix, mfw, k_cg, tri_names, min_words):
    P, ms, npost = pool(counts_u, mattr_u, row_u, codes * 2 + half, ng * 2)
    X, names, fams = stack_families(family_rates(P, ms, npost, ix, mfw, k_cg, tri_names))
    words = P[:, ix["words"]]
    ok = words >= max(min_words / 2, 1)
    return zmat(X, ok), np.array(fams), ok, words


def homogeneity(counts_u, mattr_u, df, row_u, ix, mfw, k_cg, tri_names, min_words, split, lines):
    half, how = make_halves(df, split)
    lines += [f"WITHIN-GROUP HOMOGENEITY (split-half profiles, {how}; distance = mean |z difference| over non-chargram features (cosine distance where stated),",
              f"halves need >= {int(min_words/2):,} words; every comparison uses equal-size halves)", ""]
    out = {"split": how}

    # A. audience x platform: stability, specificity, identification
    codes, uniq = group_codes(df, ["audience_type", "platform"], GC)
    ng = len(uniq)
    Z, fams, ok, words = half_profiles(counts_u, mattr_u, row_u, codes, ng, half, ix, mfw, k_cg, tri_names, min_words)
    aud = uniq["audience_type"].values; plat = uniq["platform"].values
    valid = np.array([ok[2 * g] and ok[2 * g + 1] for g in range(ng)])
    vg = np.flatnonzero(valid)
    ratio = np.array([min(words[2 * g], words[2 * g + 1]) / max(words[2 * g], words[2 * g + 1]) for g in vg])
    lines += [f"  half balance (words in the smaller half / larger half, audience x platform groups): median {np.median(ratio):.2f}, minimum {ratio.min():.2f}", ""]
    res = {}
    def _cos(A, B):
        An = A / np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-12)
        Bn = B / np.maximum(np.linalg.norm(B, axis=1, keepdims=True), 1e-12)
        return 1.0 - An @ Bn.T
    for label, cols, metric in [("all style features", ~np.isin(fams, CG_FAMILIES), "burrows"), ("MFW only (Burrows Delta)", fams == "mfw", "burrows"),
                                ("MFW only (Cosine Delta, Evert et al. 2017)", fams == "mfw", "cosine"), ("grammar and POS only", np.isin(fams, ["pos", "grammar"]), "burrows")]:
        if not cols.any():
            continue
        Zc = Z[:, cols]
        H0, H1 = Zc[0::2][vg], Zc[1::2][vg]
        n = len(vg)
        if metric == "cosine":
            M, M2 = _cos(H1, H0), _cos(H0, H1)
        else:
            M = np.array([np.abs(H1[i][None, :] - H0).mean(1) for i in range(n)])      # h1_i vs h0_j
            M2 = np.array([np.abs(H0[i][None, :] - H1).mean(1) for i in range(n)])     # h0_i vs h1_j
        Dm = 0.5 * (M + M2)
        within = np.diag(Dm)
        a_, p_ = aud[vg], plat[vg]
        recs = []
        for i in range(n):
            same_a = (a_ == a_[i]) & (p_ != p_[i])
            same_p = (p_ == p_[i]) & (a_ != a_[i])
            bp = Dm[i, same_a].mean() if same_a.any() else np.nan
            ba = Dm[i, same_p].mean() if same_p.any() else np.nan
            rank = int((M[i] < M[i, i]).sum()) + 1
            recs.append({"audience": a_[i], "platform": p_[i], "within": float(within[i]),
                         "between_platform": float(bp), "between_audience": float(ba),
                         "ratio_platform": float(bp / within[i]), "ratio_audience": float(ba / within[i]), "id_rank": rank})
        r = pd.DataFrame(recs)
        res[label] = {"records": recs, "summary": {
            "groups": n, "median_within": float(r["within"].median()),
            "median_between_platform": float(r["between_platform"].median()),
            "median_between_audience": float(r["between_audience"].median()),
            "share_between_platform_gt_within": float((r["ratio_platform"] > 1).mean()),
            "share_between_audience_gt_within": float((r["ratio_audience"] > 1).mean()),
            "id_top1": float((r["id_rank"] == 1).mean()), "id_top3": float((r["id_rank"] <= 3).mean()),
            "id_chance_top1": 1 / n}}
        sm = res[label]["summary"]
        lines += [f"  audience x platform, {label} ({n} groups with both halves qualifying)",
                  f"    median distance: within group {sm['median_within']:.3f} | to same audience, other platform {sm['median_between_platform']:.3f} | to same platform, other audience {sm['median_between_audience']:.3f}",
                  f"    share of groups farther from other platforms than from their own other half: {sm['share_between_platform_gt_within']:.1%}; farther from other audiences: {sm['share_between_audience_gt_within']:.1%}",
                  f"    profile identification (match a half to its other half among {n}): top-1 {sm['id_top1']:.1%} (chance {sm['id_chance_top1']:.1%}), top-3 {sm['id_top3']:.1%}"]
    out["audience_platform"] = res
    lines.append("")

    # B. topic x platform: the within-platform versus cross-platform comparison (analogue of LL / RR / LR)
    codes, uniq = group_codes(df, ["canonical_topic", "platform"], GC)
    ng = len(uniq)
    Z, fams, ok, _ = half_profiles(counts_u, mattr_u, row_u, codes, ng, half, ix, mfw, k_cg, tri_names, min_words)
    pos = {(t_, p_): g for g, (t_, p_) in enumerate(zip(uniq["canonical_topic"], uniq["platform"]))}
    topics = sorted(set(uniq["canonical_topic"]))
    rows = []
    for label, cols in [("all style features", ~np.isin(fams, CG_FAMILIES)), ("MFW only (Burrows Delta)", fams == "mfw"), ("grammar and POS only", np.isin(fams, ["pos", "grammar"]))]:
        if not cols.any():
            continue
        Zc = Z[:, cols]
        d = lambda i, j: float(np.abs(Zc[i] - Zc[j]).mean())
        for t in topics:
            for p, q in combinations(PLATFORMS, 2):
                gp, gq = pos.get((t, p)), pos.get((t, q))
                if gp is None or gq is None or not (ok[2*gp] and ok[2*gp+1] and ok[2*gq] and ok[2*gq+1]):
                    continue
                wp, wq = d(2*gp, 2*gp+1), d(2*gq, 2*gq+1)
                cr = 0.5 * (d(2*gp, 2*gq+1) + d(2*gp+1, 2*gq))
                rows.append({"measure": label, "topic": t, "platform_a": p, "platform_b": q,
                             "within_a": wp, "within_b": wq, "cross": cr})
    tf = pd.DataFrame(rows)
    if len(tf):
        tf.to_parquet("stylo_homogeneity_topics.parquet", index=False)
        out["topic_platform"] = {}
        for label in tf["measure"].unique():
            sub = tf[tf["measure"] == label]
            lines.append(f"  topic x platform, {label}: for each topic and platform pair, within-platform split-half distance (LL, RR) versus cross-platform distance (LR)")
            lines.append(f"    {'pair':<20}{'topics':>7}{'within A':>10}{'within B':>10}{'cross':>8}{'cross > both':>14}{'cross > mean':>14}")
            summ = {}
            for (p, q), g in sub.groupby(["platform_a", "platform_b"]):
                both = float((g["cross"] > np.maximum(g["within_a"], g["within_b"])).mean())
                mean_ = float((g["cross"] > 0.5 * (g["within_a"] + g["within_b"])).mean())
                summ[f"{p}~{q}"] = {"topics": int(len(g)), "within_a": float(g["within_a"].mean()), "within_b": float(g["within_b"].mean()),
                                    "cross": float(g["cross"].mean()), "share_cross_gt_both": both, "share_cross_gt_mean_within": mean_}
                lines.append(f"    {p+' ~ '+q:<20}{len(g):>7}{g['within_a'].mean():>10.3f}{g['within_b'].mean():>10.3f}{g['cross'].mean():>8.3f}{both:>14.1%}{mean_:>14.1%}")
            out["topic_platform"][label] = summ
            lines.append("")
    else:
        lines += ["  topic x platform: no topic has two platforms with qualifying halves at this --min-words", ""]
    topic_matched_identification(counts_u, mattr_u, df, row_u, ix, mfw, k_cg, tri_names, min_words, half, lines, out)
    with open("stylo_homogeneity.json", "w", encoding="utf-8") as f:
        json.dump(out, f)
    return lines



def _ind(codes, n):
    from scipy import sparse
    return sparse.csr_matrix((np.ones(len(codes)), (codes, np.arange(len(codes)))), shape=(n, len(codes)))


def pooled_rates_blocked(counts_u, mattr_u, row_u, codes, ng, ix, mfw, k_cg, tri_names, block_groups=40_000):
    """Pooled feature rates for many groups (e.g. authors), computed in blocks of groups to bound memory.
    Returns float32 [ng, F], words per group, names, fams."""
    order = np.argsort(codes, kind="stable")
    sc = codes[order]
    edges = list(range(0, ng, block_groups)) + [ng]
    bounds = np.searchsorted(sc, edges)
    out, words_all, names, fams = None, np.zeros(ng), None, None
    for b in range(len(edges) - 1):
        lo, hi = bounds[b], bounds[b + 1]
        g0, g1 = edges[b], edges[b + 1]
        if hi <= lo:
            continue
        rows = order[lo:hi]
        P, ms, npost = pool(counts_u, mattr_u, row_u[rows], codes[rows] - g0, g1 - g0)
        X, names, fams = stack_families(family_rates(P, ms, npost, ix, mfw, k_cg, tri_names))
        if out is None:
            out = np.zeros((ng, X.shape[1]), dtype=np.float32)
        out[g0:g1] = X
        words_all[g0:g1] = P[:, ix["words"]]
        del P, X
    return out, words_all, np.array(names), np.array(fams)


def bh_fdr(p):
    """Benjamini-Hochberg adjusted p-values."""
    p = np.asarray(p, dtype=np.float64)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order] * n / (np.arange(n) + 1)
    adj = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.minimum(adj, 1.0)
    return out


def group_moments(ind_w, A0, V, block=160):
    """N, S, Q = weighted counts, sums and sums of squares per group and feature, computed in feature blocks.
    ind_w: sparse [groups, rows] indicator carrying the row weights; A0: float32 values with NaN set to 0; V: uint8 validity."""
    G_, F_ = ind_w.shape[0], A0.shape[1]
    N, S, Q = np.zeros((G_, F_)), np.zeros((G_, F_)), np.zeros((G_, F_))
    for c0 in range(0, F_, block):
        a = A0[:, c0:c0 + block]
        N[:, c0:c0 + block] = ind_w @ V[:, c0:c0 + block].astype(np.float32)
        S[:, c0:c0 + block] = ind_w @ a
        Q[:, c0:c0 + block] = ind_w @ (a * a)
    return N, S, Q


def _wind(g, ng, w):
    from scipy import sparse
    return sparse.csr_matrix((np.asarray(w, dtype=np.float64), (g, np.arange(len(g)))), shape=(ng, len(g)))


def oneway_stats(A, g, ng, w=None, A0=None, V=None):
    """One-way ANOVA per feature (columns of A) across groups g, one observation per row (authors).
    Optional non-negative weights w (bootstrap multiplicities). Returns F, p, omega^2, epsilon^2."""
    from scipy import stats
    if A0 is None:
        V = np.isfinite(A).astype(np.uint8)
        A0 = np.nan_to_num(A.astype(np.float32, copy=True), nan=0.0, posinf=0.0, neginf=0.0)
    ind_w = _wind(g, ng, np.ones(len(g)) if w is None else w)
    N, S, Q = group_moments(ind_w, A0, V)
    with np.errstate(divide="ignore", invalid="ignore"):
        Nt, St, Qt = N.sum(0), S.sum(0), Q.sum(0)
        sst = Qt - St ** 2 / Nt
        ssb = np.where(N > 0, S ** 2 / np.where(N > 0, N, 1), 0.0).sum(0) - St ** 2 / Nt
        ssw = sst - ssb
        k = (N > 0).sum(0)
        dfb, dfw = np.maximum(k - 1, 1), np.maximum(Nt - k, 1)
        msb, msw = ssb / dfb, ssw / dfw
        F = msb / msw
        p = stats.f.sf(F, dfb, dfw)
        omega = (ssb - dfb * msw) / (sst + msw)
        eps = (ssb - dfb * msw) / sst
    return np.nan_to_num(F), np.nan_to_num(p, nan=1.0), np.nan_to_num(np.clip(omega, 0, 1)), np.nan_to_num(np.clip(eps, 0, 1))


def author_level(counts_u, mattr_u, df, row_u, ix, mfw, k_cg, tri_names, min_author_words, max_cells=1_500_000):
    """Pooled rates per (author, audience, platform) for authors with >= min_author_words words in that cell.
    One row per author-cell: the unit of analysis that avoids pseudo-replication (Card et al. 2020)."""
    if "profile_id" not in df.columns or df["profile_id"].notna().mean() < 0.9:
        return None
    codes, keys = group_codes(df, ["profile_id", "audience_type", "platform"], GC)
    words = np.bincount(codes, weights=counts_u[row_u, ix["words"]].astype(np.float64), minlength=len(keys))
    keep = words >= min_author_words
    if keep.sum() > max_cells:
        rng = np.random.RandomState(0)
        sel = rng.choice(np.flatnonzero(keep), max_cells, replace=False)
        keep = np.zeros(len(keys), bool); keep[sel] = True
        log(f"  author level: capped at a random {max_cells:,} author cells (seed 0) to bound memory")
    remap = np.full(len(keys), -1, dtype=np.int64)
    remap[keep] = np.arange(int(keep.sum()))
    rc = remap[codes]
    rows = rc >= 0
    log(f"  author level: {len(keys):,} author x audience x platform cells, {int(keep.sum()):,} with >= {min_author_words} words "
        f"({rows.mean():.1%} of rows); {df['profile_id'].nunique():,} distinct authors")
    A, w_auth, names, fams = pooled_rates_blocked(counts_u, mattr_u, row_u[rows], rc[rows], int(keep.sum()), ix, mfw, k_cg, tri_names)
    k = keys[keep].reset_index(drop=True)
    return {"A": A, "words": w_auth, "keys": k, "names": names, "fams": fams}


def author_stats(auth, lines, q=0.05):
    """Author-level one-way ANOVA per feature: platform effect, and audience effect within each platform;
    Benjamini-Hochberg across features; omega^2 (Okada 2013; Lakens 2013)."""
    A, k, names, fams = auth["A"], auth["keys"], auth["names"], auth["fams"]
    V = np.isfinite(A).astype(np.uint8)
    A0 = np.nan_to_num(A, nan=0.0, posinf=0.0, neginf=0.0)
    recs = []
    pc, pu = pd.factorize(k["platform"])
    F, p, om, ep = oneway_stats(None, pc, len(pu), A0=A0, V=V)
    padj = bh_fdr(p)
    recs.append(pd.DataFrame({"factor": "platform", "within": "all", "feature": names, "family": fams, "F": F, "p": p, "p_bh": padj, "omega2": om, "eps2": ep}))
    lines += [f"AUTHOR-LEVEL ANOVA (one observation per author x audience x platform cell, n={len(A):,}; Benjamini-Hochberg across {len(names)} features, q={q})",
              f"  platform effect: {int((padj < q).sum())} of {len(names)} features significant; omega^2 mean {om.mean():.4f}, median {np.median(om):.4f}"]
    lines.append("  omega^2 by family (platform): " + "; ".join(f"{f} {om[fams == f].mean():.3f}" for f in FAMILIES if (fams == f).any()))
    top = np.argsort(-om)[:8]
    lines.append("  largest platform omega^2: " + "; ".join(f"{names[i]} ({om[i]:.3f})" for i in top))
    for p_ in PLATFORMS:
        m = (k["platform"] == p_).values
        if m.sum() < 100:
            continue
        ac, au = pd.factorize(k.loc[m, "audience_type"])
        if len(au) < 3:
            continue
        F, p, om, ep = oneway_stats(None, ac, len(au), A0=A0[m], V=V[m])
        padj = bh_fdr(p)
        recs.append(pd.DataFrame({"factor": "audience", "within": p_, "feature": names, "family": fams, "F": F, "p": p, "p_bh": padj, "omega2": om, "eps2": ep}))
        rf = om[np.isin(fams, RENDER_FAMILIES)]
        topi = [i for i in np.argsort(-om) if fams[i] in RENDER_FAMILIES][:6]
        lines.append(f"  audience effect on {p_} ({len(au)} audiences, {int(m.sum()):,} authors): {int((padj < q).sum())} features significant; "
                     f"omega^2 mean {om.mean():.4f}; largest (rendered families): " + "; ".join(f"{names[i]} ({om[i]:.3f})" for i in topi))
    out = pd.concat(recs, ignore_index=True)
    out.to_parquet("stylo_author_anova.parquet", index=False)
    lines.append("")
    return out


def author_bootstrap(auth, cell_keys, B, seed=0):
    """Bootstrap over AUTHORS (not posts) of the audience x platform profile rates: for each cell, authors are
    resampled with replacement B times and the word-weighted pooled rate recomputed. Returns point, lo, hi, sd per
    cell x feature (95% percentile interval) and a 90% interval for the platform omega^2 per feature.
    Memory: one float32 copy of the author matrix plus a uint8 validity mask; all products are sparse x dense in feature blocks."""
    A, words, k = auth["A"], auth["words"], auth["keys"]
    cell_index = {(r.audience_type, r.platform): i for i, r in enumerate(cell_keys.itertuples())}
    cc = np.array([cell_index.get((a_, p_), -1) for a_, p_ in zip(k["audience_type"], k["platform"])])
    ok = cc >= 0
    A = A[ok]; ww = words[ok]; cc = cc[ok]; n = int(ok.sum())
    V = np.isfinite(A).astype(np.uint8)
    A0 = np.nan_to_num(A, nan=0.0, posinf=0.0, neginf=0.0)
    del A
    nc = len(cell_keys)
    rng = np.random.RandomState(seed)
    sizes = np.bincount(cc, minlength=nc)
    pc, pu = pd.factorize(k.loc[ok, "platform"].values)
    R = np.zeros((B, nc, A0.shape[1]), dtype=np.float32)
    OM = np.zeros((B, A0.shape[1]), dtype=np.float32)
    order = np.argsort(cc, kind="stable")
    starts = np.r_[0, np.cumsum(sizes)]
    def profile(w):
        ind_w = _wind(cc, nc, w * ww)
        N, S, _ = group_moments(ind_w, A0, V)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(N > 0, S / N, np.nan)
    for b in range(B):
        w = np.zeros(n)
        for c in range(nc):
            if sizes[c]:
                pos = order[starts[c]:starts[c + 1]]
                w[pos] = rng.multinomial(sizes[c], np.full(sizes[c], 1.0 / sizes[c]))
        R[b] = profile(w)
        _, _, OM[b], _ = oneway_stats(None, pc, len(pu), w=w, A0=A0, V=V)
    point = profile(np.ones(n))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        lo, hi = np.nanpercentile(R, 2.5, axis=0), np.nanpercentile(R, 97.5, axis=0)
        sd = np.nanstd(R, axis=0)
    om_lo, om_hi = np.percentile(OM, 5, axis=0), np.percentile(OM, 95, axis=0)
    return {"point": point, "lo": lo, "hi": hi, "sd": sd, "omega2_lo": om_lo, "omega2_hi": om_hi, "B": B, "n_authors": n}


def twoway_partition(level_cells, names, fams, min_words, lines, iters=40):
    """Per feature and platform: weighted R^2 of topic alone, audience alone, and the additive audience + topic model
    fitted by alternating weighted means on audience x topic cells (unbalanced two-way decomposition, after
    Mikros and Argiri 2007). The audience increment given topic is the audience signal that is not topic mix."""
    keys, X, nw, low = level_cells["keys"], level_cells["X"], level_cells["n_words"], level_cells["low"]
    recs = []
    for p_ in PLATFORMS:
        m = (keys["platform"].values == p_) & ~low
        if m.sum() < 20:
            continue
        Y = X[m].astype(np.float64); w = nw[m].astype(np.float64)
        a, au = pd.factorize(keys.loc[m, "audience_type"]); t, tu = pd.factorize(keys.loc[m, "canonical_topic"])
        if len(au) < 3 or len(tu) < 3:
            continue
        valid = np.isfinite(Y); Y0 = np.where(valid, Y, 0.0); W = valid * w[:, None]
        Ia, It = _ind(a, len(au)), _ind(t, len(tu))
        def gmean(I, R):
            with np.errstate(divide="ignore", invalid="ignore"):
                return np.nan_to_num((I @ (R * W)) / np.maximum(I @ W, 1e-12))
        mu = (Y0 * W).sum(0) / np.maximum(W.sum(0), 1e-12)
        R0 = Y0 - mu
        sst = (W * R0 ** 2).sum(0)
        alpha_only = gmean(Ia, R0); tau_only = gmean(It, R0)
        ss_a = (W * (R0 - alpha_only[a]) ** 2).sum(0); ss_t = (W * (R0 - tau_only[t]) ** 2).sum(0)
        alpha, tau = np.zeros_like(alpha_only), np.zeros_like(tau_only)
        for _ in range(iters):
            alpha = gmean(Ia, R0 - tau[t]); tau = gmean(It, R0 - alpha[a])
        ss_add = (W * (R0 - alpha[a] - tau[t]) ** 2).sum(0)
        with np.errstate(divide="ignore", invalid="ignore"):
            r2a, r2t, r2add = 1 - ss_a / sst, 1 - ss_t / sst, 1 - ss_add / sst
        recs.append(pd.DataFrame({"platform": p_, "feature": names, "family": fams, "cells": int(m.sum()), "audiences": len(au), "topics": len(tu),
                                  "r2_audience": np.nan_to_num(r2a), "r2_topic": np.nan_to_num(r2t), "r2_additive": np.nan_to_num(r2add),
                                  "inc_audience_given_topic": np.nan_to_num(np.maximum(r2add - r2t, 0)), "inc_topic_given_audience": np.nan_to_num(np.maximum(r2add - r2a, 0))}))
    if not recs:
        return None
    tw = pd.concat(recs, ignore_index=True)
    tw.to_parquet("stylo_twoway.parquet", index=False)
    g = tw.groupby("family")[["r2_audience", "r2_topic", "r2_additive", "inc_audience_given_topic", "inc_topic_given_audience"]].mean()
    lines += [f"TWO-WAY AUDIENCE x TOPIC PARTITION (per platform, audience x topic cells with >= {min_words} words, word-weighted additive model; mean over platforms and features of each family)",
              f"  {'family':<12}{'audience':>10}{'topic':>10}{'additive':>10}{'+aud|topic':>12}{'+topic|aud':>12}"]
    for f in FAMILIES:
        if f in g.index:
            r = g.loc[f]
            lines.append(f"  {f:<12}{r['r2_audience']:>10.3f}{r['r2_topic']:>10.3f}{r['r2_additive']:>10.3f}{r['inc_audience_given_topic']:>12.3f}{r['inc_topic_given_audience']:>12.3f}")
    fm = tw[tw["family"].isin(RENDER_FAMILIES)].groupby("feature")["inc_audience_given_topic"].mean().sort_values(ascending=False)
    lines.append("  largest audience increment given topic (rendered families, mean over platforms): " + "; ".join(f"{k_} ({v:.3f})" for k_, v in fm.head(8).items()))
    share = (tw["inc_audience_given_topic"] > tw["inc_topic_given_audience"]).mean()
    lines += [f"  share of (feature, platform) pairs where audience given topic exceeds topic given audience: {share:.1%}", ""]
    return tw


def topic_matched_identification(counts_u, mattr_u, df, row_u, ix, mfw, k_cg, tri_names, min_words, half, lines, out):
    """Audience identification among audiences that discuss the SAME topic on the SAME platform (content control
    in the spirit of Wegmann et al. 2022): match the author-disjoint half of an audience x topic x platform cell to
    the other halves of the cells sharing its topic and platform."""
    codes, uniq = group_codes(df, ["audience_type", "canonical_topic", "platform"], GC)
    ng = len(uniq)
    Z, fams, ok, words = half_profiles(counts_u, mattr_u, row_u, codes, ng, half, ix, mfw, k_cg, tri_names, min_words)
    valid = np.array([ok[2 * g] and ok[2 * g + 1] for g in range(ng)])
    grp = pd.factorize(uniq["canonical_topic"].astype(str) + "\x00" + uniq["platform"].astype(str))[0]
    lines.append(f"TOPIC-MATCHED AUDIENCE IDENTIFICATION (within one topic on one platform; author-disjoint halves; cells need >= {int(min_words/2):,} words per half)")
    res = {}
    for label, cols in [("all style features", ~np.isin(fams, CG_FAMILIES)), ("MFW only (Burrows Delta)", fams == "mfw"), ("grammar and POS only", np.isin(fams, ["pos", "grammar"]))]:
        if not cols.any():
            continue
        Zc = Z[:, cols]
        hits = tot = 0; chance = []; within = []; between = []; groups = 0
        for g_ in np.unique(grp):
            cells = np.flatnonzero((grp == g_) & valid)
            n = len(cells)
            if n < 3:
                continue
            groups += 1
            H0, H1 = Zc[2 * cells], Zc[2 * cells + 1]
            D = np.abs(H1[:, None, :] - H0[None, :, :]).mean(2)          # D[i, j] = half1 of i vs half0 of j
            own = np.diag(D)
            hits += int((D.argmin(1) == np.arange(n)).sum()); tot += n; chance.append(n * (1.0 / n))
            within.extend(own.tolist()); between.extend(D[~np.eye(n, dtype=bool)].tolist())
        if tot:
            r = {"groups": groups, "cells": tot, "top1": hits / tot, "chance": sum(chance) / tot, "median_within": float(np.median(within)), "median_between_same_topic": float(np.median(between))}
            res[label] = r
            lines.append(f"  {label}: {groups:,} topic x platform groups, {tot:,} cells; top-1 {r['top1']:.1%} (chance {r['chance']:.1%}); "
                         f"median distance within cell {r['median_within']:.3f} vs other audiences on the same topic and platform {r['median_between_same_topic']:.3f}")
    out["topic_matched_identification"] = res
    lines.append("")


def language_report(counts_u, df, ix, thr, min_words_lang=10):
    """Heuristic language flag per unique text: share of tokens that are English function words."""
    words = counts_u[:, ix["words"]].astype(np.float64)
    share = counts_u[:, ix["en_fw"]] / np.maximum(words, 1)
    flag = (words >= min_words_lang) & (share < thr)
    lines = [f"LANGUAGE FLAG (heuristic: posts with >= {min_words_lang} words where English function words are < {thr:.0%} of tokens)",
             "  English posts typically score 25-45% on this share; Spanish, Portuguese and other languages score a few percent.",
             f"  likely non-English: {int(flag[df['u'].values].sum()):,} of {len(df):,} rows ({flag[df['u'].values].mean():.1%})"]
    f = flag[df["u"].values]
    byp = pd.Series(f).groupby(df["platform"].values).agg(["mean", "sum"])
    lines.append("  by platform: " + "; ".join(f"{p} {r['mean']:.1%} ({int(r['sum']):,})" for p, r in byp.iterrows()))
    byt = pd.Series(f).groupby(df["canonical_topic"].values).agg(["mean", "sum", "size"])
    byt = byt[byt["size"] >= 200].sort_values("mean", ascending=False).head(8)
    lines.append("  topics with the highest share (>= 200 rows): " + "; ".join(f"{t} {r['mean']:.0%}" for t, r in byt.iterrows()))
    if "post_text" in df.columns and f.any():
        fl = df[f].sample(min(60, int(f.sum())), random_state=0)
        pd.DataFrame({"platform": fl["platform"].values, "en_fw_share": share[fl["u"].values].round(3),
                      "words": words[fl["u"].values].astype(int), "text": fl["post_text"].str.slice(0, 300).str.replace("\n", " ").values}
                     ).to_csv("stylo_lang_flagged_sample.csv", index=False, encoding="utf-8-sig")
        lines.append("  60 random flagged posts written to stylo_lang_flagged_sample.csv; read a few to check the flag before trusting it")
    return flag, lines + [""]


def write_counts(path, text_ids, counts_u, mattr_u, cols, batch=500_000):
    import pyarrow as pa, pyarrow.parquet as pq
    schema = pa.schema([("text_id", pa.string())] + [(c, pa.uint32()) for c in cols] + [("mattr_sum", pa.float64())])
    with pq.ParquetWriter(path, schema, compression="zstd") as w:
        for s in range(0, len(text_ids), batch):
            e = min(s + batch, len(text_ids))
            arrs = [pa.array(text_ids[s:e])] + [pa.array(counts_u[s:e, j]) for j in range(counts_u.shape[1])] + [pa.array(mattr_u[s:e])]
            w.write_table(pa.Table.from_arrays(arrs, schema=schema))


# --- main ---
def main(a):
    t0 = time.time()
    workers = max(1, min(14, (os.cpu_count() or 4) - 1))
    k_cg = a.chargrams
    use_pos = (not a.no_pos) and os.path.exists(POS_PATH) and os.path.exists(POS_META)
    if not use_pos and not a.no_pos:
        log("  stylo_pos_unique.parquet not found: the pos, posbg and grammar families are skipped (run build_pos_layer.py first)")

    if a.reuse:
        meta = json.load(open("stylo_meta.json", encoding="utf-8"))
        if meta.get("schema", 1) < 2:
            sys.exit("stylo_unique.parquet was written by the previous version of this script (no function words, typed trigrams, richness, "
                     "sentence types ...). Run once WITHOUT --reuse to recount (about 10 minutes), then --reuse works again.")
        mfw, tri, k_cg = meta["mfw"], meta["trigrams"], len(meta["trigrams"])
        ap_names = meta.get("typed_trigrams", [])
        cols = count_columns(mfw, k_cg)
        log("reuse: loading stylo_unique.parquet ...")
        import pyarrow.parquet as pq
        pf_u = pq.ParquetFile("stylo_unique.parquet")
        have = set(pf_u.schema_arrow.names)
        if set(cols) - have:
            sys.exit("stylo_unique.parquet lacks columns this version counts; run once WITHOUT --reuse.")
        n_u = pf_u.metadata.num_rows
        pos_cols, bg_tot, pos_meta = pos_layout() if use_pos else ([], None, None)
        counts_u = np.zeros((n_u, len(cols) + len(pos_cols)), dtype=np.uint32)
        mattr_u = np.zeros(n_u, dtype=np.float64)
        text_ids = np.empty(n_u, dtype=object)
        r0 = 0
        for b in pf_u.iter_batches(batch_size=250_000, columns=["text_id", "mattr_sum"] + cols):
            r1 = r0 + b.num_rows
            text_ids[r0:r1] = b.column(0).to_numpy(zero_copy_only=False)
            mattr_u[r0:r1] = b.column(1).to_numpy()
            for j in range(len(cols)):
                counts_u[r0:r1, j] = b.column(j + 2).to_numpy()
            r0 = r1
        log(f"  {n_u:,} unique texts, {len(cols)} lexical columns [{time.time()-t0:.0f}s]")
        df = pd.read_parquet("stylo_rows.parquet")
        df["u"] = pd.Index(text_ids).get_indexer(df["text_id"].values)
        assert (df["u"].values >= 0).all(), "rows whose text is missing from stylo_unique.parquet"
        uniq_platform = None
    else:
        df = load_rows(a.limit, not a.no_cache)
        uniq = df.drop_duplicates("text_id")[["text_id", "post_text", "platform"]].reset_index(drop=True)
        texts = uniq["post_text"].tolist()
        log(f"workers={workers}  unique texts={len(texts):,}  tasks={len(texts)//CHUNK + 1}")

        log("pass 1a: word and character frequencies per platform ...")
        wcs = {p: Counter() for p in PLATFORMS}
        ccs = {p: Counter() for p in PLATFORMS}
        plat_texts = {p: uniq.loc[uniq["platform"] == p, "post_text"].tolist() for p in PLATFORMS}
        items = [(p, ch) for p in PLATFORMS for ch in split_chunks(plat_texts[p])]
        for p, wc, cc in run_pool(pass1a_chunk, items, workers):
            wcs[p].update(wc); ccs[p].update(cc)
        log(f"  pass 1a done [{time.time()-t0:.0f}s elapsed]")
        def balanced(counters, top):
            tot = {p: max(sum(c.values()), 1) for p, c in counters.items()}
            vocab = set().union(*[set(c) for c in counters.values()])
            sc = {w: np.mean([counters[p].get(w, 0) / tot[p] for p in PLATFORMS]) for w in vocab}
            return [w for w, _ in sorted(sc.items(), key=lambda kv: (-kv[1], kv[0]))[:top]], tot
        mfw, tot_words = balanced(wcs, a.mfw)
        alphabet, _ = balanced(ccs, 255)
        log(f"  top 25 MFW: {mfw[:25]}")

        tri = []
        sel_map = None
        if k_cg:
            log("pass 1b: character 3-gram frequencies per platform ...")
            acfg = {"alphabet": "".join(alphabet)}
            tri_counts = {p: np.zeros(TRI_SPACE, dtype=np.int64) for p in PLATFORMS}
            typed = {p: Counter() for p in PLATFORMS}
            for p, ks, cs, ut, ct in run_pool(pass1b_chunk, items, workers, acfg):
                tri_counts[p][ks] += cs
                if len(ut):
                    tc = typed[p]
                    for k_, v_ in zip(ut.tolist(), ct.tolist()):
                        tc[k_] += v_
            log(f"  pass 1b done [{time.time()-t0:.0f}s elapsed]")
            # typed affix + punctuation trigrams, platform-balanced like the untyped ones
            tsc = Counter()
            for p in PLATFORMS:
                tot = max(sum(typed[p].values()), 1)
                for k_, v_ in typed[p].items():
                    tsc[k_] += v_ / tot / len(PLATFORMS)
            ap_top = [k_ for k_, _ in sorted(tsc.items(), key=lambda kv: (-kv[1], kv[0]))[:k_cg]]
            ap_sorted = np.array(sorted(ap_top), dtype=np.uint32)
            ap_col = np.array([ap_top.index(int(k_)) for k_ in ap_sorted], dtype=np.int64)
            ap_names = []
            for k_ in ap_top:
                ty, key = divmod(int(k_), TRI_SPACE)
                tri_s = "".join(alphabet[(key >> s_) & 255] if ((key >> s_) & 255) < len(alphabet) else "?" for s_ in (16, 8, 0))
                ap_names.append([TRI_TYPES[ty], tri_s])
            del typed, tsc
            log(f"  top 10 typed trigrams: {ap_names[:10]}")
            score = np.zeros(TRI_SPACE)
            for p in PLATFORMS:
                tot = max(tri_counts[p].sum(), 1)
                score += tri_counts[p] / tot / len(PLATFORMS)
            keys = np.arange(TRI_SPACE, dtype=np.uint32)
            junk = ((keys >> 16) == 255) | (((keys >> 8) & 255) == 255) | ((keys & 255) == 255)
            score[junk] = 0
            top = np.argpartition(-score, k_cg)[:k_cg]
            top = top[np.argsort(-score[top], kind="stable")]
            sel_map = np.full(TRI_SPACE, -1, dtype=np.int16)
            sel_map[top] = np.arange(k_cg, dtype=np.int16)
            tri = ["".join(alphabet[(k >> s) & 255] if ((k >> s) & 255) < len(alphabet) else "?" for s in (16, 8, 0)) for k in top.tolist()]
            del tri_counts, score
            log(f"  top 15 character 3-grams: {tri[:15]}")
        cols = count_columns(mfw, k_cg)
        cfg = {"mfw": mfw, "mfw_index": {w: i for i, w in enumerate(mfw)}, "k_cg": k_cg, "mattr_w": a.mattr_window,
               "alphabet": "".join(alphabet) if k_cg else None, "sel_map": sel_map,
               "ap_sorted": ap_sorted if k_cg else None, "ap_col": ap_col if k_cg else None}
        if not k_cg:
            ap_names = []
        with open("stylo_meta.json", "w", encoding="utf-8") as f:
            json.dump({"created": datetime.now().isoformat(), "mfw": mfw, "mfw_ranking": "mean over platforms of per-platform relative frequency",
                       "tokens_per_platform": tot_words, "trigrams": tri, "typed_trigrams": ap_names, "alphabet_size": len(alphabet), "mattr_window": a.mattr_window,
                       "schema": 2, "function_words": "Koppel et al. 2005 list (512) as shipped with JStylo", "misspellings": "Writeprints list (5,513) as shipped with JStylo",
                       "segment_words": SEG_W, "mtld_threshold": MTLD_TTR, "mtld_min_words": MTLD_MIN,
                       "lexicon": {k: {"name": BIBER_LEX[k]["name"], "words": BIBER_LEX[k]["words"], "phrases": BIBER_LEX[k]["phrases"]} for k in LEX_ORDER},
                       "columns": cols}, f, indent=1, ensure_ascii=False)

        log("pass 2: per-text counts ...")
        pos_cols, bg_tot, pos_meta = pos_layout() if use_pos else ([], None, None)
        counts_u = np.zeros((len(texts), len(cols) + len(pos_cols)), dtype=np.uint32)
        mattr_u = np.zeros(len(texts), dtype=np.float64)
        n_done = run_pool_into(features_chunk, split_chunks(texts), workers, cfg, counts_u, mattr_u)
        assert n_done == len(texts)
        del texts
        log(f"  pass 2 done [{time.time()-t0:.0f}s elapsed]")
        text_ids = uniq["text_id"].values
        if not a.no_post_parquet:
            write_counts("stylo_unique.parquet", text_ids, counts_u[:, :len(cols)], mattr_u, cols)
            log("  wrote stylo_unique.parquet")
        df["u"] = pd.Index(text_ids).get_indexer(df["text_id"].values)
        assert (df["u"].values >= 0).all()
        df[[c for c in ["post_id", "audience_type", "platform", "canonical_topic", "profile_id", "text_id"] if c in df.columns]].to_parquet("stylo_rows.parquet", index=False)

    G_AP_NAMES[:] = [f"{ty} trigram '{tri_}'" for ty, tri_ in ap_names]
    if use_pos:
        log("attaching the syntactic layer (stylo_pos_unique.parquet) ...")
        pos_fill(counts_u, len(cols), text_ids, bg_tot, pos_meta)
        cols = cols + pos_cols
        del bg_tot
    ix = {c: i for i, c in enumerate(cols)}
    lang_flag, lang_lines = language_report(counts_u, df, ix, a.lang_threshold)
    filter_lines = []
    if a.filter:
        if not os.path.exists("stylo_row_flags.parquet"):
            sys.exit("--filter needs stylo_row_flags.parquet (run build_filter_layer.py first)")
        fl = pd.read_parquet("stylo_row_flags.parquet", columns=["post_id", "lang", "rt", "template"])
        fl = fl.drop_duplicates("post_id")
        m = df[["post_id"]].merge(fl, on="post_id", how="left")
        non_en = ~m["lang"].fillna("und").isin(["en", "und"]).values
        rt = m["rt"].fillna(False).astype(bool).values
        tp = m["template"].fillna(False).astype(bool).values
        n0 = len(df)
        drop = non_en | rt | tp
        filter_lines = [f"ROW FILTER (build_filter_layer.py flags): of {n0:,} rows, non-English by 3-way vote {int(non_en.sum()):,} ({non_en.mean():.2%}); "
                        f"retweets {int(rt.sum()):,} ({rt.mean():.2%}); templated posting {int(tp.sum()):,} ({tp.mean():.2%}); union dropped {int(drop.sum()):,} ({drop.mean():.2%}); kept {int((~drop).sum()):,}"]
        byp = pd.DataFrame({"platform": df["platform"].values, "drop": drop}).groupby("platform")["drop"].mean()
        filter_lines += ["  dropped share by platform: " + "; ".join(f"{p_} {v:.1%}" for p_, v in byp.items()), ""]
        log("  " + filter_lines[0])
        df = df[~drop].reset_index(drop=True)
        GC.clear()
    if a.exclude_non_english:
        keep_rows = ~lang_flag[df["u"].values]
        log(f"  --exclude-non-english (heuristic): dropping {int((~keep_rows).sum()):,} of {len(df):,} rows from every profile, effect size and check")
        df = df[keep_rows].reset_index(drop=True)
        GC.clear()
    row_u = df["u"].values
    tri_names = [f"the character sequence '{t}'" for t in tri]

    levels = {"platform": ["platform"],
              "audience_platform": ["audience_type", "platform"],
              "topic_platform": ["canonical_topic", "platform"],
              "audience_topic_platform": ["audience_type", "canonical_topic", "platform"]}
    cell_tables, level_data = [], {}
    for lv, keys in levels.items():
        codes, uniques = group_codes(df, keys, GC)
        P, ms, n_posts = pool(counts_u, mattr_u, row_u, codes, len(uniques))
        fam = family_rates(P, ms, n_posts, ix, mfw, k_cg, tri_names)
        X, names, fams = stack_families(fam)
        n_words = P[:, ix["words"]]
        low = n_words < a.min_words
        Z = zmat(X, ~low if (~low).sum() > 2 else np.ones(len(low), bool))
        key_df = uniques
        t = key_df.copy()
        t.insert(0, "level", lv)
        t["n_posts"], t["n_words"], t["low_n"] = n_posts, n_words.astype(np.int64), low
        t = pd.concat([t, pd.DataFrame(X, columns=names), pd.DataFrame(Z, columns=["z " + n for n in names])], axis=1)
        cell_tables.append(t)
        level_data[lv] = dict(keys=key_df, X=X, Z=Z, names=names, fams=fams, low=low, fam=fam, n_posts=n_posts, n_words=n_words)
        log(f"  {lv}: {len(t):,} groups, low-n (<{a.min_words} words): {int(low.sum()):,}  [{time.time()-t0:.0f}s elapsed]")
    pd.concat(cell_tables, ignore_index=True).to_parquet("stylo_cells.parquet", index=False)

    # audience x platform: per-family Delta, JSD, z-deltas, renderings
    L = level_data["audience_platform"]
    kd, Z, names, fams, low, fam = L["keys"], L["Z"], L["names"], L["fams"], L["low"], L["fam"]
    ok = np.isin(fams, RENDER_FAMILIES)
    idx = {(r.audience_type, r.platform): i for i, r in enumerate(kd.itertuples())}
    deltas = {"feature_names": names, "feature_family": fams.tolist(), "pairs": {}, "z_delta": {}}
    rend = {"profile": {}, "profile_short": {}, "contrast": {}, "contrast_short": {}}
    mfw_cols = fams == "mfw"
    for (aud, plat), i in idx.items():
        if not low[i]:
            rend["profile"][f"{aud}|{plat}"] = render_profile(aud, plat, Z[i], names, ok, int(L["n_posts"][i]))
            rend["profile_short"][f"{aud}|{plat}"] = render_profile(aud, plat, Z[i], names, ok, int(L["n_posts"][i]), k=6)
    for aud in sorted(set(k[0] for k in idx)):
        for src, tgt in permutations(PLATFORMS, 2):
            if (aud, src) in idx and (aud, tgt) in idx:
                i, j = idx[(aud, src)], idx[(aud, tgt)]
                if low[i] or low[j]:
                    continue
                dz = Z[j] - Z[i]
                deltas["z_delta"][f"{aud}|{src}->{tgt}"] = dz.round(4).tolist()
                rend["contrast"][f"{aud}|{src}->{tgt}"] = render_contrast(aud, src, tgt, dz, names, ok)
                rend["contrast_short"][f"{aud}|{src}->{tgt}"] = render_contrast(aud, src, tgt, dz, names, ok, k=6)
        for src, tgt in combinations(PLATFORMS, 2):
            if (aud, src) in idx and (aud, tgt) in idx:
                i, j = idx[(aud, src)], idx[(aud, tgt)]
                if low[i] or low[j]:
                    continue
                d = np.abs(Z[i] - Z[j])
                zi, zj = Z[i][mfw_cols], Z[j][mfw_cols]
                cosd = 1.0 - float(zi @ zj / max(np.linalg.norm(zi) * np.linalg.norm(zj), 1e-12))
                rec = {"delta_all": float(d.mean()), "burrows_delta_mfw": float(d[mfw_cols].mean()), "cosine_delta_mfw": cosd,
                       "delta_by_family": {f: float(d[fams == f].mean()) for f in FAMILIES if (fams == f).any()},
                       "jsd_mfw": jsd(fam["mfw"][0][i] + 1e-12, fam["mfw"][0][j] + 1e-12),
                       "jsd_wordlen": jsd(fam["wordlen"][0][i][:-1] + 1e-12, fam["wordlen"][0][j][:-1] + 1e-12),
                       "n_words_source": int(L["n_words"][i]), "n_words_target": int(L["n_words"][j])}
                if "chargram" in fam:
                    rec["jsd_chargram"] = jsd(fam["chargram"][0][i] + 1e-12, fam["chargram"][0][j] + 1e-12)
                deltas["pairs"][f"{aud}|{src}~{tgt}"] = rec

    # author-level statistics and bootstrap (needed by the renderings for stability gating)
    auth, boot = None, None
    if not a.no_author:
        log("author-level pooling ...")
        auth = author_level(counts_u, mattr_u, df, row_u, ix, mfw, k_cg, tri_names, a.min_author_words, a.max_author_cells)
        if auth is None:
            log("  no profile_id column (or mostly missing): author-level statistics skipped")
        elif a.bootstrap > 0:
            boot = author_bootstrap(auth, kd, a.bootstrap)
            ci = kd.copy()
            ci["n_authors_total"] = boot["n_authors"]
            for arr, nm in [(boot["point"], "point"), (boot["lo"], "lo"), (boot["hi"], "hi"), (boot["sd"], "sd")]:
                ci = pd.concat([ci, pd.DataFrame(arr, columns=[f"{nm} {n_}" for n_ in names])], axis=1)
            ci.to_parquet("stylo_profile_ci.parquet", index=False)
            log(f"  author bootstrap done: {boot['B']} draws over {boot['n_authors']:,} author cells [{time.time()-t0:.0f}s elapsed]")

    # content-light renderings: register, punctuation, structure, readability only (no single words, no character n-grams)
    lm = light_mask(names, fams)
    units = feature_units(names, fams)
    Xk = L["X"]
    okg = ~low
    gm = np.nanmean(Xk[okg], axis=0); gs = np.nanstd(Xk[okg], axis=0); gs[~np.isfinite(gs) | (gs == 0)] = 1.0
    zglob = np.nan_to_num((Xk - gm) / gs)
    rend["light_platform"], rend["light_audience_on_platform"], rend["light_audience_on_platform_short"] = {}, {}, {}
    rend["light_contrast"], rend["light_contrast_short"] = {}, {}
    zin = np.zeros_like(zglob)
    for p_ in PLATFORMS:
        ip = [i for (a_, pp_), i in idx.items() if pp_ == p_ and not low[i]]
        if len(ip) < 5:
            continue
        mp, sp = np.nanmean(Xk[ip], axis=0), np.nanstd(Xk[ip], axis=0)
        sp[~np.isfinite(sp) | (sp == 0)] = 1.0
        rend["light_platform"][p_] = render_light_profile(f"Typical {PLAT_LABEL.get(p_, p_)} writing, compared with the other platforms:", np.nan_to_num((mp - gm) / gs), names, lm,
                                                          raw=mp, ref=gm, units=units)
        for (a_, pp_), i in idx.items():
            if pp_ == p_ and not low[i]:
                zin[i] = np.nan_to_num((Xk[i] - mp) / sp)
                stable = None
                if boot is not None:
                    stable = (boot["lo"][i] > mp) | (boot["hi"][i] < mp)      # the author-bootstrap CI excludes the platform's audience mean
                gate = " (features shown only where the author-bootstrap 95% CI excludes the platform mean)" if boot is not None else ""
                head = f"{a_} writing on {PLAT_LABEL.get(p_, p_)} (n={int(L['n_posts'][i])}), compared with other audiences on {PLAT_LABEL.get(p_, p_)}{gate}:"
                rend["light_audience_on_platform"][f"{a_}|{p_}"] = render_light_profile(head, zin[i], names, lm, raw=Xk[i], ref=mp, units=units, stable=stable)
                rend["light_audience_on_platform_short"][f"{a_}|{p_}"] = render_light_profile(head, zin[i], names, lm, k=6, raw=Xk[i], ref=mp, units=units, stable=stable)
    for aud in sorted(set(k[0] for k in idx)):
        for src, tgt in permutations(PLATFORMS, 2):
            if (aud, src) in idx and (aud, tgt) in idx:
                i, j = idx[(aud, src)], idx[(aud, tgt)]
                if low[i] or low[j]:
                    continue
                dz = zglob[j] - zglob[i]
                stable = None
                if boot is not None:
                    stable = (boot["lo"][j] > boot["hi"][i]) | (boot["hi"][j] < boot["lo"][i])     # the two cells' CIs do not overlap
                rend["light_contrast"][f"{aud}|{src}->{tgt}"] = render_light_contrast(aud, src, tgt, dz, names, lm, raw=Xk[j], ref=Xk[i], units=units, stable=stable)
                rend["light_contrast_short"][f"{aud}|{src}->{tgt}"] = render_light_contrast(aud, src, tgt, dz, names, lm, k=6, raw=Xk[j], ref=Xk[i], units=units, stable=stable)
    with open("stylo_deltas.json", "w", encoding="utf-8") as f:
        json.dump(deltas, f)
    with open("stylo_renderings.json", "w", encoding="utf-8") as f:
        json.dump(rend, f, ensure_ascii=False, indent=1)
    log(f"  deltas: {len(deltas['z_delta']):,} ordered pairs, {len(deltas['pairs']):,} unordered; renderings: {len(rend['profile']):,} profiles")

    if not a.no_variance:
        log("variance partitioning and spread ...")
        gspec = {"platform": ["platform"], "audience": ["audience_type"], "topic": ["canonical_topic"],
                 "audience_platform": ["audience_type", "platform"], "topic_platform": ["canonical_topic", "platform"],
                 "cell": ["audience_type", "canonical_topic", "platform"]}
        gcodes, guniq = {}, {}
        for g, keys in gspec.items():
            c, u = group_codes(df, keys, GC)
            gcodes[g], guniq[g] = (c, len(u)), u
        acc, vnames, vfams = moments_pass(counts_u, mattr_u, row_u, gcodes, ix, mfw, k_cg, tri_names)
        vf_post = variance_frame(acc, vnames, vfams, "post")
        # profile level: weighted by words, over cells with enough text
        cl = level_data["audience_topic_platform"]
        keep = ~cl["low"]
        ck = cl["keys"][keep].reset_index(drop=True)
        cX = cl["X"][keep]
        cvalid = np.isfinite(cX)
        cmom = {}
        for g in ["platform", "audience", "topic", "audience_platform", "topic_platform"]:
            keys = gspec[g]
            cc, cu = group_codes(ck, keys)
            cmom[g] = cell_moments(cX, cl["n_words"][keep].astype(np.float64), cvalid, cc, len(cu))
        vf_cell = variance_frame(cmom, vnames, vfams, "cell_profile", weighted=True)
        pd.concat([vf_post, vf_cell], ignore_index=True).to_parquet("stylo_variance.parquet", index=False)
        var_lines = variance_lines(vf_post, "per-post feature values; share of post-to-post variance attributable to each factor")
        var_lines += variance_lines(vf_cell, f"cell profiles, weighted by words, {int(keep.sum()):,} audience x topic x platform cells with >= {a.min_words} words; epsilon^2 approximate")
        # within-group spread: per-post mean and SD of every feature, for platforms and audience x platform groups
        for g in ["platform", "audience_platform"]:
            N, S, Q = acc[g]
            with np.errstate(divide="ignore", invalid="ignore"):
                mean = S / N
                sd = np.sqrt(np.maximum(Q / N - mean ** 2, 0) * N / np.maximum(N - 1, 1))
            u = guniq[g]
            kdf = u.copy()
            kdf.insert(0, "level", g)
            kdf["n_posts"] = N.max(axis=1).astype(np.int64)
            sp = pd.concat([kdf, pd.DataFrame(mean, columns=["mean " + n for n in vnames]), pd.DataFrame(sd, columns=["sd " + n for n in vnames])], axis=1)
            sp.to_parquet(f"stylo_spread_{g}.parquet", index=False)
        del acc
        log(f"  variance partitioning done [{time.time()-t0:.0f}s elapsed]")
        lines_pre = var_lines
    else:
        lines_pre = []
    tw_lines = []
    twoway_partition(level_data["audience_topic_platform"], np.array(names), fams, a.min_words, tw_lines)
    log(f"  two-way partition done [{time.time()-t0:.0f}s elapsed]")
    auth_lines = []
    if auth is not None:
        author_stats(auth, auth_lines)
        if boot is not None:
            anova = pd.read_parquet("stylo_author_anova.parquet")
            pl_ = anova[anova["factor"] == "platform"].set_index("feature")
            lo_, hi_ = boot["omega2_lo"], boot["omega2_hi"]
            auth_lines.append(f"  platform omega^2 with 90% author-bootstrap CI ({boot['B']} draws), by family: " + "; ".join(
                f"{f} {pl_.loc[np.array(names)[fams == f], 'omega2'].mean():.3f} [{lo_[fams == f].mean():.3f}, {hi_[fams == f].mean():.3f}]" for f in FAMILIES if (fams == f).any()))
            auth_lines.append("")
        del auth
    hom_lines = homogeneity(counts_u, mattr_u, df, row_u, ix, mfw, k_cg, tri_names, a.min_words, a.split, [])
    log(f"  homogeneity done [{time.time()-t0:.0f}s elapsed]")

    lines = [f"STYLOMETRY CHECKS  {datetime.now().isoformat()}",
             f"rows={len(df):,} unique texts={len(counts_u):,} MFW={len(mfw)} chargrams={k_cg} features={len(names)}", ""]
    pl = level_data["platform"]
    lines.append("PLATFORM-LEVEL DISTANCES (z-scored across the four platform profiles; mean |z difference| per family)")
    for (i, p), (j, q) in combinations(list(enumerate(pl["keys"]["platform"])), 2):
        d = np.abs(pl["Z"][i] - pl["Z"][j])
        fam_s = "  ".join(f"{f}={d[pl['fams'] == f].mean():.2f}" for f in FAMILIES if (pl["fams"] == f).any())
        lines.append(f"  {p:<9} ~ {q:<9} burrows_mfw={d[pl['fams']=='mfw'].mean():.3f}  {fam_s}")
    lines.append("")
    if deltas["pairs"]:
        vals = [d["burrows_delta_mfw"] for d in deltas["pairs"].values()]
        lines += [f"AUDIENCE-LEVEL Burrows Delta (MFW) across platform pairs: mean={np.mean(vals):.3f} min={np.min(vals):.3f} max={np.max(vals):.3f}", ""]
    lines += filter_lines + lang_lines + lines_pre + tw_lines + auth_lines + hom_lines
    checks(counts_u, mattr_u, df, ix, mfw, k_cg, tri_names, lines, a.diag_sample)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.decomposition import PCA
    c = level_data["audience_topic_platform"]
    okc = ~c["low"]
    if okc.sum() > 10:
        Q = PCA(2, random_state=0).fit_transform(c["Z"][okc])
        fig, ax = plt.subplots(figsize=(8, 7))
        pl_ = c["keys"]["platform"].values[okc]
        for p in PLATFORMS:
            m = pl_ == p
            ax.scatter(Q[m, 0], Q[m, 1], s=4, alpha=0.4, label=f"{p} (n={int(m.sum()):,} cells)")
        ax.legend(markerscale=4); ax.set_title(f"Stylometric profiles of audience x topic x platform cells (>= {a.min_words} words), PCA(2)")
        fig.savefig("stylo_plot_cells.png", dpi=130, bbox_inches="tight"); plt.close(fig)
    with open("stylo_checks.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("\n".join(lines))
    log(f"done in {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mfw", type=int, default=150)
    ap.add_argument("--chargrams", type=int, default=200, help="number of character 3-grams (0 disables)")
    ap.add_argument("--mattr-window", type=int, default=50)
    ap.add_argument("--min-words", type=int, default=1000, help="groups with fewer words are flagged low_n and excluded from z-scoring")
    ap.add_argument("--diag-sample", type=int, default=120_000, help="posts used for the family-ablation classifiers")
    ap.add_argument("--lang-threshold", type=float, default=0.12, help="posts with >=10 words and an English function-word share below this are flagged likely non-English")
    ap.add_argument("--exclude-non-english", action="store_true", help="drop flagged posts from every profile, effect size and check")
    ap.add_argument("--no-cache", action="store_true", help="do not write or read the parquet cache of the dataset columns (saves disk)")
    ap.add_argument("--no-variance", action="store_true", help="skip the per-post variance partitioning pass")
    ap.add_argument("--split", choices=["author", "post"], default="author", help="how split-half profiles are formed")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--reuse", action="store_true", help="skip counting; rebuild profiles and checks from stylo_unique.parquet")
    ap.add_argument("--no-post-parquet", action="store_true", help="do not write stylo_unique.parquet (disables --reuse later)")
    ap.add_argument("--no-pos", action="store_true", help="do not attach stylo_pos_unique.parquet even if present")
    ap.add_argument("--filter", action="store_true", help="drop retweets, templated posts and non-English rows using stylo_row_flags.parquet")
    ap.add_argument("--min-author-words", type=int, default=50, help="author x audience x platform cells with fewer words are left out of the author-level statistics")
    ap.add_argument("--bootstrap", type=int, default=200, help="author bootstrap draws for profile CIs (0 disables)")
    ap.add_argument("--no-author", action="store_true", help="skip the author-level statistics and bootstrap")
    ap.add_argument("--max-author-cells", type=int, default=1_500_000, help="random cap on author x audience x platform cells in the author-level statistics (memory)")
    main(ap.parse_args())
