from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from app.database.session import get_db
from app.schemas.listing import ListingListResponse, ListingQueryParams, ListingResponse
from app.services.listing_service import get_all_listings, get_listing_by_id

router = APIRouter(prefix="/listings", tags=["listings"])


@router.get("", response_model=ListingListResponse)
def read_listings(
    city: Annotated[str | None, Query(description="Sehir adina gore kismi arama (ornek: Istanbul)", example="Istanbul")] = None,
    district: Annotated[str | None, Query(description="Ilce adina gore kismi arama (ornek: Kadikoy)", example="Kadikoy")] = None,
    neighborhood: Annotated[str | None, Query(description="Mahalle adina gore arama", example="Fenerbahce Mah")]= None,
    fuzzy_location: Annotated[
        bool,
        Query(description="Lokasyon aramalarinda benzer eslesme ac/kapa", example=True),
    ] = True,
    location_similarity_threshold: Annotated[
        float,
        Query(ge=0.5, le=1.0, description="Fuzzy eslesme benzerlik esigi", example=0.72),
    ] = 0.72,
    near_lat: Annotated[float | None, Query(ge=-90, le=90, description="Merkez enlem", example=40.987)] = None,
    near_lng: Annotated[float | None, Query(ge=-180, le=180, description="Merkez boylam", example=29.03)] = None,
    radius_km: Annotated[float | None, Query(gt=0, le=100, description="Yari cap (km)", example=5)] = None,
    min_price: Annotated[float | None, Query(ge=0, description="Minimum fiyat", example=3000000)] = None,
    max_price: Annotated[float | None, Query(ge=0, description="Maksimum fiyat", example=10000000)] = None,
    min_m2: Annotated[float | None, Query(ge=0, description="Minimum brut m2", example=80)] = None,
    max_m2: Annotated[float | None, Query(ge=0, description="Maksimum brut m2", example=160)] = None,
    min_room_count_total: Annotated[int | None, Query(ge=0, le=70, description="Minimum toplam oda", example=2)] = None,
    max_room_count_total: Annotated[int | None, Query(ge=0, le=70, description="Maksimum toplam oda", example=4)] = None,
    min_room_count_living: Annotated[int | None, Query(ge=0, le=20, description="Minimum salon sayisi", example=1)] = None,
    max_room_count_living: Annotated[int | None, Query(ge=0, le=20, description="Maksimum salon sayisi", example=2)] = None,
    room_count_main: Annotated[int | None, Query(ge=0, le=50, description="Ana oda sayisi", example=2)] = None,
    room_count_living: Annotated[int | None, Query(ge=0, le=20, description="Salon sayisi", example=1)] = None,
    room_count_total: Annotated[int | None, Query(ge=0, le=70, description="Toplam oda sayisi", example=3)] = None,
    room_layout_raw: Annotated[str | None, Query(description="Oda plani exact eslesme", example="2+1")] = None,
    listing_type: Annotated[Literal["satilik", "kiralik"] | None, Query()] = None,
    property_type: Annotated[Literal["daire", "villa", "arsa", "isyeri", "mustakil"] | None, Query()] = None,
    is_active: Annotated[bool | None, Query()] = None,
    sort_by: Annotated[
        Literal["price", "published_at", "source_updated_at"],
        Query(description="Siralama alani", example="price"),
    ] = "published_at",
    sort_order: Annotated[Literal["asc", "desc"], Query(description="Siralama yonu", example="asc")] = "desc",
    page: Annotated[int, Query(ge=1, description="Sayfa numarasi", example=1)] = 1,
    page_size: Annotated[int, Query(ge=1, le=100, description="Sayfa basina kayit", example=10)] = 10,
    db: Session = Depends(get_db),
):
    # Liste endpointi filtreleme, siralama ve sayfalama ile frontend'e hazir veri saglar.
    params = ListingQueryParams(
        city=city,
        district=district,
        neighborhood=neighborhood,
        fuzzy_location=fuzzy_location,
        location_similarity_threshold=location_similarity_threshold,
        near_lat=near_lat,
        near_lng=near_lng,
        radius_km=radius_km,
        min_price=min_price,
        max_price=max_price,
        min_m2=min_m2,
        max_m2=max_m2,
        min_room_count_total=min_room_count_total,
        max_room_count_total=max_room_count_total,
        min_room_count_living=min_room_count_living,
        max_room_count_living=max_room_count_living,
        room_count_main=room_count_main,
        room_count_living=room_count_living,
        room_count_total=room_count_total,
        room_layout_raw=room_layout_raw,
        listing_type=listing_type,
        property_type=property_type,
        is_active=is_active,
        sort_by=sort_by,
        sort_order=sort_order,
        page=page,
        page_size=page_size,
    )
    result = get_all_listings(db, params)
    return ListingListResponse.create(
        items=result["items"],
        total=result["total"],
        page=result["page"],
        page_size=result["page_size"],
    )


@router.get("/{listing_id}", response_model=ListingResponse)
def read_listing(listing_id: int, db: Session = Depends(get_db)):
    # Tek bir ilani kimligine gore getirir; bulunamazsa 404 doner.
    listing = get_listing_by_id(db, listing_id)
    if listing is None:
        raise HTTPException(status_code=404, detail="Listing not found")
    return listing
