"""
prune_noise_clusters.py
-----------------------
Removes noise clusters from canonical vocabulary files in one pass.

Noise categories cut:
  - Retweet format clusters (no topic)
  - Deleted/removed/anonymized post clusters
  - Single-word reply clusters (yes, no, congrats, thank you, amazing, emoji-only, etc.)
  - Named-person congratulation clusters (congratulating chris/jason/etc.)
  - Near-identical promotional spam (financial advisor duplicates, real estate bots, etc.)
  - Job board bot clusters
  - Shortened link / image link / URL-only clusters
  - Keyword-only clusters (agent, prompts, playbook, crack, lfg, etc.)
  - Platform meta-commentary boilerplate

Kept:
  - Language cohesion clusters (Spanish, French, German, etc.) -- real content
  - Legitimate low-conf clusters with genuine topic uncertainty
  - Anything with genuine signal even if noisy

Usage:
  python prune_noise_clusters.py          # dry run -- shows what would be cut
  python prune_noise_clusters.py --apply  # actually deletes from vocab files
"""

import os, sys, json, re

BERTOPIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'bertopic_v4')

DOMAINS = [
    'Business_and_Entrepreneurship',
    'Education_and_EdTech',
    'Finance_and_Investing',
    'Healthcare',
    'Marketing_and_Growth',
    'Professional_Services',
    'Technology_and_Engineering',
]

# --- Noise name patterns -- exact or substring matches (all lowercase) ---
# A cluster name matching ANY of these is cut.
NOISE_NAME_PATTERNS = [
    # Retweet / format clusters
    'retweet',
    'context-free retweet',
    'retweet engagement',

    # Deleted / removed / anonymized
    'removed deleted posts',
    'deleted anonymized',
    'mass deleted',
    'anonymized deleted',
    'automated post removal',

    # Single-word / near-identical reply noise
    'single word yes',
    'single word no',
    'single word replies',
    'single word negative',
    'single word affirmative',
    'yes replies',
    'yes affirmation replies',
    'emphatic yes',
    'enthusiastic yes replies',
    'no replies',
    'emphatic no responses',
    'nope one word replies',
    'emphatic never responses',
    'nothing one word replies',
    'short yes no answers',
    'short affirmative replies',
    'short agreement replies',
    'short positive replies',
    'short generic replies',
    'yes you can replies',
    'frequency answer replies',
    'numeric reply answers',
    'numeric answer replies',
    'numeric replies to count questions',
    'number sequence',
    'percentage figure replies',
    'time duration answers',
    'single emoji reactions',
    'emoji only reactions',
    'emoji only posts',
    'emoji delimited numeric tables',
    'emoji-only reactions',
    'congratulations emoji replies',
    'congratulations emoji comments',
    'congratulation emoji replies',
    'congratulation replies',
    'congratulations replies',
    'congratulatory replies',
    'congratulatory comment replies',
    'congratulatory comment duplicates',
    'congratulatory well deserved comments',
    'congratulations comments',
    'congratulations messages',
    'congratulations and thank you replies',
    'generic praise comments',
    'generic article praise comments',
    'generic enthusiastic praise comments',
    'excited anticipation comments',
    'excited anticipation',
    'amazing exclamation reactions',
    'generic amazing reactions',
    'love this comments',
    'lets go exclamations',
    'lfg exclamation posts',
    'lfg excitement reactions',
    'launch congratulation comments',
    'thank you replies',
    'thanks for sharing replies',
    'thanks and acknowledgment replies',
    'thanks for helpful reply',
    'thanks for advice replies',
    'thanks for the suggestion',
    'thanking professionals by name',
    'thank you replies to phds',
    'expressions of agreement',
    'short yes no answers',
    'yes no answers',
    'do your own homework',
    'homework cheating admonishment',
    'legend praise comments',
    'survey exchange requests',
    'list sharing replies',
    'numbered list replies',
    'numbered list fragments',
    'map comments and feedback',

    # Named-person congratulations (near-duplicate noise)
    'congratulating chris',
    'congratulations to chris',
    'congratulating jason',
    'congratulations to jason',
    'congratulations messages to jason',
    'congratulating nick',
    'congratulations messages to nick',
    'congratulating brian',
    'congratulations to brian',
    'congratulating kevin',
    'congratulations messages to kevin',
    'congratulating paul',
    'congratulations to paul',
    'congratulating tim',
    'congratulations to tim',
    'congratulating matt',
    'congratulations messages to matt',
    'congratulating eric',
    'congratulations to eric',
    'congratulating ben',
    'congratulations and thanks to ben',
    'congratulating jason',
    'congratulations to jason',
    'congratulating daniel',
    'congratulations comments to daniel',
    'congratulations comments to matt',

    # Keyword-only / single-token clusters
    'agent keyword posts',
    'prompts',
    'playbook',
    'crack exclamation posts',
    'matrix keyword mentions',
    'dragon mentions',
    'mask discussion',
    'mobile app mentions',
    'year references and new year',
    'printing and printers',
    'practice experience',
    'professional practice experience',

    # URL / link / image only
    'shortened link only posts',
    'image link posts',
    'image link comment replies',
    'image-only link posts',
    'image-only reply posts',
    'image reply comments',
    'image source attributions',
    'bare url',
    'url only',

    # Spam / promotional duplicates
    'get rich quick spam',
    'cash giveaway promotions',
    'iherb promo code spam',
    'crypto trading bot signals',
    'stock trader group promotion',
    'web3 commerce giveaway promotion',
    'sports site self-promotion',
    'refrigerated trailer sales promotions',
    'epos system ownership promotion',
    'product photoshoot app promotion',
    'highlite browser extension promotion',
    'deliberai product promotion',
    'bundle social api promotion',
    'krible ai vtuber promotion',
    'encrypted communication platform promotion',
    'property flow hq promotion',
    'subscription renewal reminder promotion',
    'startup customer acquisition steps',
    'south florida realtor promotions',
    'affiliate program directory listings',
    'newsletter subscription promotion',
    'automated follow thank-you messages',
    'video like-for-like exchange',
    'discounted sneaker promo codes',
    'offshore sales hire promotions',
    'freelance social media management promotion',
    'marketing business coaching promotions',
    'luxury hospitality marketing agency',
    'local marketing agency promotion',
    'spain sme advertising posts',
    'spanish sme advertising posts',
    'indie game playtest outreach',
    'audioreactive video generation tools',
    'land flipping training promos',
    'financial fraud awareness campaign',
    'subreddit chat room boilerplate',
    'hacker news discussion links',
    'detailed report link posts',
    'ediscovery leaders weekly webcast',
    'plagiarism check service ads',
    'academic writing service ads',
    'homemade pet food recipe',
    'nousresearch repo commit links',
    'surveillance vote bot posts',
    'xbox gamertag squad invitations',
    'game clan recruitment messages',
    'film festival submission announcements',
    'level completion bot replies',
    'daily puzzle game streaks',
    'game build and strategy advice',
    'showcase megathread moderator notices',
    'history forum moderation removals',
    'requests to join group',
    'account join anniversary posts',
    'verified achievement badges',
    'teacher cpd course completions',
    'education live chat announcements',

    # Job board bots (near-identical templated)
    'job board postings',
    'software developer job postings',
    'nigeria job vacancy postings',
    'hong kong ui/ux',
    'web3/crypto job listings',
    'dutch-language job board',
    'medical sales job board',
    'ahmedabad job portal',
    'uk care and support worker vacancy',
    'government and public sector job',
    'entry-level job ads',
    'remote job listings',
    'legal job advertisements',
    'job seeker self promotion',

    # Financial advisor spam (near-identical duplicates)
    'financial advisor promotional posts',
    'weekly market wrap duplicates',
    'weekly market wrap commentary',
    'weekly market commentary',
    'weekly market commentary snapshot',
    'weekly stock market recap',
    'weekly market recap',
    'daily market recap',
    'market strategist insights promotion',
    'market outlook promotional duplicates',
    'q4 2025 market recap',
    'midterm election market outlook',
    'midterm election investor guide',
    'midyear investment outlook promotion',
    '2026 investment outlook',
    'federal reserve rate outlook',
    'retirement risk management outreach',
    'retirement advisor promotion',
    'retirement savings review promotion',
    'retirement financial planning',
    'long-term care planning',
    'life insurance promotional posts',
    'insurance advisor promotional posts',
    'wealth transfer planning promotions',
    'year-end financial planning promotion',
    'financial planning promotional posts',
    'financial planning study resolutions',
    'financial advisor promotional',
    'business exit planning promotion',
    'offshore sales hire',
    'real estate agent reviews',
    'automated real estate listing',
    'real estate listing posts',
    'luxury real estate newsletter',
    'marin county real estate newsletter',
    'bunbury real estate listings',
    'automated customer review notifications',
    'daily blog cross-posting announcements',
    'indonesia tax and accounting',
    'promotional content',
    'trump narcissistic personality disorder',
    'canada strays duplicate posts',
    'mbr repeated posts',
    'india demonetization faq',
    'political argument reply thread',

    # Platform boilerplate / moderation noise
    'quora platform meta commentary',
    'linkedin platform usage strategy',
    'social platform usage strategy',
    'complaints about ai generated questions',
    'apologetic declined question replies',
    'links to similar answers',
    'placeholder title posts',
    'random character strings',
    'incoherent narcissism rant fragments',
    'timestamped number sequence lists',
    'keep lookin up sign-off',
    'couple rating comments',
    'sports betting slip codes',
    'personalized christmas ornament listings',
    'dt hazelrig short replies',
]

# --- Noise reasoning patterns -- if name doesn't match, check reasoning ---
NOISE_REASONING_PATTERNS = [
    'near-identical',
    'near-duplicate',
    'identical copies',
    'identical one-word',
    'identical one-line',
    'identical short',
    'identical repeated',
    'identical copies of one',
    'identical copies of the same',
    'identical copies of a single',
    'same promotional',
    'same boilerplate',
    'same template',
    'noise cluster',
    'duplicate noise',
    'spam',
    'placeholder text',
    'only the placeholder',
    'only their format',
    'only the format',
    'only their language',  # catches language-cohesion -- BUT we whitelist these below
    'only the word',
    'only by being truncated retweet',
    'only the generic retweet format',
    'no shared topic',
    'no common topic',
    'no topical content',
    'no substantive',
    'no real content',
    'no other content',
    'no other topical',
    'formatting artifact',
    'mass-deletion',
    'mass deletion',
    'post-deletion tool',
    'auto-generated',
    'automated bot',
    'moderation bot',
    'templated bot',
]

# --- Whitelist -- names matching these are NEVER cut even if patterns match ---
# Language cohesion clusters and legitimate ambiguous content.
WHITELIST_PATTERNS = [
    'spanish',
    'french',
    'german',
    'italian',
    'portuguese',
    'indonesian',
    'turkish',
    'dutch',
    'romanian',
    'polish',
    'vietnamese',
    'swedish',
    'danish',
    'norwegian',
    'finnish',
    'hungarian',
    'slavic',
    'arabic',
    'hindi',
    'hinglish',
    'korean',
    'japanese',
    'chinese',
    'thai',
    'tagalog',
    'malay',
    'swahili',
    'south asian',
    'southeast asian',
    'nordic',
    'scandinavian',
    'latin american',
    'african',
    'indian',
    'brazilian',
    'multilingual',
    # Legitimate low-conf
    'general ai commentary',
    'ai adoption and careers',
    'design and documentation software',
    'fat bear week',
    'ai companionship',
    'web3 project promotion',   # Vietnamese web3 -- real content
    'vietnamese crypto',
    'italian medical',
    'dutch healthcare',
    'turkish teachers',
    'romanian business',
    'romanian online community',
    'german business',
    'german b2b',
    'polish language social',
    'french marketing',
    'french business',
    'spanish professional',
    'startup founder growth content',
    'leadership and career reflections',
    'pricing and sales dollar figures',
    'ai adoption',
    'weekly market wrap',    # keep the non-duplicate ones
    'african politics',
    'turkish housing',
    'turkish news commentary',
    'turkish social media',
    'south florida realtor',  # has local content value
]

def is_whitelisted(name, reasoning):
    name_l = name.lower()
    for w in WHITELIST_PATTERNS:
        if w in name_l:
            return True
    return False

def is_noise(name, reasoning, size):
    name_l      = name.lower()
    reasoning_l = reasoning.lower()

    # Whitelist wins
    if is_whitelisted(name, reasoning):
        return False, None

    # Check name patterns
    for pat in NOISE_NAME_PATTERNS:
        if pat in name_l:
            return True, f"name match: '{pat}'"

    # Check reasoning patterns -- but only for small clusters (size < 5000)
    # Large clusters with noise reasoning might still have signal
    if size < 5000:
        for pat in NOISE_REASONING_PATTERNS:
            if pat in reasoning_l:
                # Double-check it's not whitelisted via reasoning
                if not is_whitelisted(name, reasoning):
                    return True, f"reasoning match: '{pat}'"

    return False, None


def process_domain(domain, apply=False):
    path = os.path.join(BERTOPIC_DIR, domain, f"canonical_vocabulary_{domain}.json")
    if not os.path.exists(path):
        print(f"  MISSING: {path}")
        return 0, 0

    with open(path, encoding='utf-8') as f:
        vocab = json.load(f)

    to_cut   = {}
    to_keep  = {}

    for cid, val in vocab.items():
        name      = val.get('name', '')
        reasoning = val.get('reasoning', '')
        size      = val.get('size', 0)
        conf      = val.get('confidence', '')

        # Only review low-confidence clusters
        if conf != 'low':
            to_keep[cid] = val
            continue

        noise, reason = is_noise(name, reasoning, size)
        if noise:
            to_cut[cid] = (name, size, reason)
        else:
            to_keep[cid] = val

    n_cut  = len(to_cut)
    n_keep = len(to_keep)

    print(f"\n  {domain}")
    print(f"    Total: {len(vocab)}  |  Cut: {n_cut}  |  Keep: {n_keep}")

    if to_cut:
        print(f"    Cutting:")
        for cid, (name, size, reason) in sorted(to_cut.items(), key=lambda x: -x[1][1]):
            print(f"      c{cid:<5} {size:>6} posts  [{name}]  ({reason})")

    if apply and n_cut > 0:
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(to_keep, f, indent=2, ensure_ascii=False)
        print(f"    Saved: {len(to_keep)} clusters remaining")

    return n_cut, len(vocab)


if __name__ == '__main__':
    apply = '--apply' in sys.argv
    mode  = 'APPLY' if apply else 'DRY RUN'
    print(f"\n{'='*60}")
    print(f"  NOISE CLUSTER PRUNING -- {mode}")
    print(f"{'='*60}")
    if not apply:
        print("  (pass --apply to actually delete)\n")

    total_cut   = 0
    total_all   = 0

    for domain in DOMAINS:
        n_cut, n_all = process_domain(domain, apply=apply)
        total_cut += n_cut
        total_all += n_all

    print(f"\n{'='*60}")
    print(f"  Total clusters:  {total_all}")
    print(f"  Would cut:       {total_cut}")
    print(f"  Would keep:      {total_all - total_cut}")
    print(f"{'='*60}")
    if not apply:
        print("\n  Run with --apply to execute.")
