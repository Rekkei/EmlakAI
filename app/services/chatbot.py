"""Rule-based real-estate chatbot: parses Turkish user messages into listing
filters and produces a short natural-language explanation of the top picks.

LLM enhancement (Mistral via Ollama) is attempted opportunistically but the
service degrades gracefully to template-based replies when Ollama is offline."""
import logging
import re
from dataclasses import dataclass, field
from typing import Optional

from sqlalchemy import asc, desc
from sqlalchemy.orm import Session

from app.agents.base import BaseAgent
from app.models.listing import Listing

logger = logging.getLogger(__name__)

KNOWN_DISTRICTS = [
    "kadikoy", "besiktas", "uskudar", "atasehir", "beylikduzu",
    "sisli", "sariyer", "bakirkoy", "maltepe", "pendik", "kartal",
    "beyoglu", "fatih", "bahcelievler",
]

_QUIET_WORDS = ("sessiz", "sakin", "huzurlu", "rahat")
_CENTRAL_WORDS = ("merkez", "merkezi", "istanbulun icinde", "orta")
_LUXURY_WORDS = ("luks", "premium", "yuksek", "pahalı", "bahçeli", "villa")
_BUDGET_WORDS = ("ucuz", "uygun", "ekonomik", "az para")
_FAMILY_WORDS = ("aile", "cocuklu", "çocuklu", "geniş", "cocuk var", "çocuk var")
_INVEST_WORDS = ("yatirim", "yatırım", "gelir", "kiralık potansiyel")
_PET_WORDS = ("köpek", "kopek", "kedi", "evcil hayvan", "bahçe", "bahce", "pet friendly", "hayvan")
_STUDENT_WORDS = ("ogrenci", "öğrenci", "üniversite", "universitesi", "ders", "okul")
_ELDERLY_WORDS = ("yaşlı", "yasli", "emekli", "asansor", "asansör", "zemin", "giriş")
_REMOTE_WORDS = ("evden calis", "home office", "ofis", "calisma odasi", "net", "internet")
_NATURE_WORDS = ("orman", "park", "yeşil", "yesil", "doğa", "doga", "ağaç", "agac", "nehir")
_NIGHTLIFE_WORDS = ("gece", "bar", "restoran", "eğlence", "kafe", "alışveriş", "alisveris")


@dataclass
class ChatFilters:
    district: Optional[str] = None
    min_price: Optional[float] = None
    max_price: Optional[float] = None
    min_rooms: Optional[int] = None
    max_rooms: Optional[int] = None
    min_area: Optional[float] = None
    max_area: Optional[float] = None
    min_lifestyle: Optional[float] = None
    sort_by: str = "lifestyle_score"
    keywords: list[str] = field(default_factory=list)
    context: str = ""

    def to_dict(self) -> dict:
        d = {k: v for k, v in self.__dict__.items() if v not in (None, [], "")}
        return d


def _strip(text: str) -> str:
    return text.lower().replace("ı", "i").replace("ğ", "g").replace("ş", "s") \
        .replace("ç", "c").replace("ö", "o").replace("ü", "u").replace("İ", "i")


def _parse_price_token(num_text: str, unit: str) -> Optional[float]:
    try:
        value = float(num_text.replace(".", "").replace(",", "."))
    except ValueError:
        return None
    unit = unit.lower()
    if unit.startswith("m"):
        value *= 1_000_000
    elif unit.startswith("b") or unit == "k":
        value *= 1_000
    return value


def parse_message(message: str) -> ChatFilters:
    f = ChatFilters()
    text = _strip(message)

    for d in KNOWN_DISTRICTS:
        if d in text:
            f.district = d
            f.keywords.append(d.title())
            break

    layout = re.search(r"(\d)\s*\+\s*(\d)", text)
    if layout:
        rooms = int(layout.group(1)) + int(layout.group(2))
        f.min_rooms = rooms
        f.max_rooms = rooms
        f.keywords.append(f"{layout.group(1)}+{layout.group(2)}")
    else:
        oda = re.search(r"(\d)\s*oda", text)
        if oda:
            n = int(oda.group(1))
            f.min_rooms = n
            f.max_rooms = n + 1
            f.keywords.append(f"{n} oda")

    cap = re.search(
        r"(?:max(?:imum)?|en fazla|altinda|altında|alti|altı|kadar)\s*"
        r"(\d+(?:[.,]\d+)?)\s*(milyon|m|bin|b|tl|k)?",
        text,
    )
    if not cap:
        cap = re.search(
            r"(\d+(?:[.,]\d+)?)\s*(milyon|m|bin|b|tl|k)\s*(?:altinda|altında|alti|alti|kadar|max)",
            text,
        )
    if cap:
        unit = cap.group(2) or "milyon"
        v = _parse_price_token(cap.group(1), unit)
        if v:
            f.max_price = v

    floor = re.search(
        r"(?:min(?:imum)?|en az|uzeri|üzeri|ustu|üstü|baslayan|başlayan)\s*"
        r"(\d+(?:[.,]\d+)?)\s*(milyon|m|bin|b|tl|k)?",
        text,
    )
    if floor:
        unit = floor.group(2) or "milyon"
        v = _parse_price_token(floor.group(1), unit)
        if v:
            f.min_price = v

    area = re.search(r"(\d{2,4})\s*(?:m2|m²|metre|metrekare)", text)
    if area:
        f.min_area = float(area.group(1))
        f.keywords.append(f"{int(area.group(1))} m²")

    if any(w in text for w in _PET_WORDS):
        f.keywords.append("evcil hayvan dostu")
        f.min_lifestyle = 6.5
        f.context = "pets"
    if any(w in text for w in _STUDENT_WORDS):
        f.keywords.append("ogrenciye uygun")
        if f.max_price is None:
            f.max_price = 2_500_000
        f.min_lifestyle = 7.0
        f.context = "student"
    if any(w in text for w in _FAMILY_WORDS):
        f.keywords.append("aileye uygun")
        if f.min_rooms is None:
            f.min_rooms = 3
        f.min_lifestyle = 7.5
        f.context = "family"
    if any(w in text for w in _ELDERLY_WORDS):
        f.keywords.append("yasli dostu")
        if f.min_rooms is None:
            f.min_rooms = 2
        f.min_lifestyle = 6.0
        f.context = "elderly"
    if any(w in text for w in _REMOTE_WORDS):
        f.keywords.append("evden calisma")
        f.min_lifestyle = 6.0
        f.context = "remote"
    if any(w in text for w in _NATURE_WORDS):
        f.keywords.append("dogal")
        f.min_lifestyle = 7.5
        f.context = "nature"
    if any(w in text for w in _NIGHTLIFE_WORDS):
        f.keywords.append("aktif sosyal")
        f.context = "nightlife"
    if any(w in text for w in _LUXURY_WORDS):
        f.keywords.append("lüks")
        if f.min_price is None:
            f.min_price = 5_000_000
        f.sort_by = "price_desc"
    if any(w in text for w in _BUDGET_WORDS):
        f.keywords.append("uygun fiyat")
        if f.max_price is None:
            f.max_price = 4_000_000
        f.sort_by = "price_asc"
    if any(w in text for w in _QUIET_WORDS):
        f.keywords.append("sakin")
        f.min_lifestyle = 7.0
    if any(w in text for w in _CENTRAL_WORDS):
        f.keywords.append("merkez")
        f.sort_by = "lifestyle_score"
    if any(w in text for w in _INVEST_WORDS):
        f.keywords.append("yatırımlık")
        f.sort_by = "price_asc"
        if f.max_price is None:
            f.max_price = 3_500_000

    return f


def match_listings(db: Session, filters: ChatFilters, limit: int = 5) -> list[Listing]:
    q = db.query(Listing).filter(Listing.is_active.is_(True))

    if filters.district:
        q = q.filter(Listing.district_canonical == filters.district)
    if filters.min_price is not None:
        q = q.filter(Listing.price >= filters.min_price)
    if filters.max_price is not None:
        q = q.filter(Listing.price <= filters.max_price)
    if filters.min_rooms is not None:
        q = q.filter(Listing.room_count_total >= filters.min_rooms)
    if filters.max_rooms is not None:
        q = q.filter(Listing.room_count_total <= filters.max_rooms)
    if filters.min_area is not None:
        q = q.filter(Listing.area_m2 >= filters.min_area)
    if filters.max_area is not None:
        q = q.filter(Listing.area_m2 <= filters.max_area)
    if filters.min_lifestyle is not None:
        q = q.filter(Listing.lifestyle_score >= filters.min_lifestyle)

    if filters.sort_by == "price_asc":
        q = q.order_by(asc(Listing.price))
    elif filters.sort_by == "price_desc":
        q = q.order_by(desc(Listing.price))
    else:
        q = q.order_by(desc(Listing.lifestyle_score), asc(Listing.price))

    return q.limit(limit).all()


def _format_price(price) -> str:
    return f"₺{int(price):,}".replace(",", ".")


def _contextual_explanation(context: str, picks: list[Listing]) -> str:
    if not picks:
        return ""
    best = picks[0]
    if context == "pets":
        return f"\n\n🐕 **Köpek/Kedi için ideal**: {best.title} yaşam puanı {best.lifestyle_score or 0:.1f}/10 ile bahçe ve çevre dostu. Parklar ve yeşil alanlar yakın!"
    elif context == "family":
        return f"\n\n👨-👩-👧-👦 **Aileniz için**: {best.title} {best.room_count_total} oda, {best.area_m2:.0f} m² ile geniş. Okullar ve oyun alanları yakın."
    elif context == "student":
        return f"\n\n🎓 **Öğrenciye uygun**: {best.title} uygun fiyat ve merkezi konum. Sosyal yaşam puanı {best.lifestyle_score or 0:.1f}/10."
    elif context == "elderly":
        return f"\n\n👴 **Yaşlılar için**: {best.title} erişilebilir konumda, sağlık hizmetleri yakın (yaşam puanı {best.lifestyle_score or 0:.1f}/10)."
    elif context == "remote":
        return f"\n\n💻 **Evden çalışma için**: {best.title} sessiz çevrede. İnternet ve ışık avantajlı."
    elif context == "nature":
        return f"\n\n🌳 **Doğaya yakın**: {best.title} yeşil alanlar ve parklar başında (yaşam puanı {best.lifestyle_score or 0:.1f}/10)."
    elif context == "nightlife":
        return f"\n\n🎉 **Sosyal ve aktif**: {best.title} kafe, bar ve restoranlar yakın. Eğlence merkezinde!"
    return ""


def build_reply(message: str, filters: ChatFilters, picks: list[Listing], total: int) -> str:
    if not picks:
        bits = []
        if filters.district:
            bits.append(filters.district.title())
        if filters.max_price:
            bits.append(f"{_format_price(filters.max_price)} altında")
        if filters.min_rooms:
            bits.append(f"{filters.min_rooms}+ oda")
        criteria = ", ".join(bits) if bits else "verdiğin kriterler"
        return f"Üzgünüm, {criteria} için uygun ilan bulamadım. Bütçe veya tercihini esnetir misin?"

    llm_reply = _llm_explain(message, filters, picks, total)
    if llm_reply:
        return llm_reply

    intro_bits = []
    if filters.keywords:
        intro_bits.append(", ".join(filters.keywords))
    if filters.max_price and filters.min_price:
        intro_bits.append(f"{_format_price(filters.min_price)} - {_format_price(filters.max_price)}")
    elif filters.max_price:
        intro_bits.append(f"max {_format_price(filters.max_price)}")
    elif filters.min_price:
        intro_bits.append(f"min {_format_price(filters.min_price)}")
    intro = " · ".join(intro_bits) if intro_bits else "tercihlerin"

    lines = [f"Harika! {intro} için {total} ilan buldum. İlk {len(picks)} tavsiye:"]
    for i, l in enumerate(picks, 1):
        score = l.lifestyle_score or 0
        verdict = {"underpriced": "ucuz", "fair": "adil", "overpriced": "pahalı"}.get(
            (l.price_verdict or "fair"), "adil"
        )
        lines.append(
            f"{i}. **{l.title}** — {_format_price(l.price)} · {l.area_m2:.0f} m² · "
            f"{l.room_count_total} oda · ✨ {score:.1f}/10 · fiyat {verdict}"
        )

    lines.append(_contextual_explanation(filters.context, picks))
    return "\n".join(lines)


def _llm_explain(message: str, filters: ChatFilters, picks: list[Listing], total: int) -> Optional[str]:
    agent = BaseAgent()
    if not agent.is_ollama_available():
        return None
    listings_text = "\n".join(
        f"- {l.title}: {int(l.price)} TRY, {l.area_m2:.0f} m², {l.room_count_total} oda, {l.district}, yaşam {l.lifestyle_score or 0:.1f}/10"
        for l in picks
    )
    prompt = (
        "Sen bir Türk emlak danışmanısın. Kullanıcı isteği ve eşleşen ilanlar veriliyor. "
        "Kısa (3-5 cümle), Türkçe, samimi bir cevap üret. Neden seçtiğini açıkla.\n\n"
        f"İstek: {message}\n\n"
        f"Öneriler ({total} toplam):\n{listings_text}\n\nCevap:"
    )
    try:
        return agent.call_llm(prompt)
    except Exception as e:
        logger.debug(f"LLM explain failed: {e}")
        return None
