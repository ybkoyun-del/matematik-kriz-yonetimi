import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from io import StringIO

st.set_page_config(page_title="MATEMATİKLE KRİZ YÖNETİMİ", page_icon="📊", layout="wide")

PROVINCES = [
"Adana","Adıyaman","Afyonkarahisar","Ağrı","Aksaray","Amasya","Ankara","Antalya","Ardahan","Artvin",
"Aydın","Balıkesir","Bartın","Batman","Bayburt","Bilecik","Bingöl","Bitlis","Bolu","Burdur",
"Bursa","Çanakkale","Çankırı","Çorum","Denizli","Diyarbakır","Düzce","Edirne","Elazığ","Erzincan",
"Erzurum","Eskişehir","Gaziantep","Giresun","Gümüşhane","Hakkari","Hatay","Iğdır","Isparta","İstanbul",
"İzmir","Kahramanmaraş","Karabük","Karaman","Kars","Kastamonu","Kayseri","Kırıkkale","Kırklareli","Kırşehir",
"Kilis","Kocaeli","Konya","Kütahya","Malatya","Manisa","Mardin","Mersin","Muğla","Muş",
"Nevşehir","Niğde","Ordu","Osmaniye","Rize","Sakarya","Samsun","Siirt","Sinop","Sivas",
"Şanlıurfa","Şırnak","Tekirdağ","Tokat","Trabzon","Tunceli","Uşak","Van","Yalova","Yozgat","Zonguldak"
]
REQUIRED = ["il","deprem_gosterge","sel_yagis_gosterge","sel_tasinma_gosterge",
            "yangin_meteoroloji_gosterge","yangin_gecmis_gosterge"]

def minmax(series):
    s = pd.to_numeric(series, errors="coerce")
    lo, hi = s.min(), s.max()
    if pd.isna(lo) or pd.isna(hi):
        return pd.Series(np.nan, index=s.index)
    if hi == lo:
        return pd.Series(50.0, index=s.index)
    return (s - lo) / (hi - lo) * 100

def calculate(df, weights):
    out = df.copy()
    # Inputs are raw indicators; each is converted to 0-100 relative to the uploaded dataset.
    out["deprem_puani"] = minmax(out["deprem_gosterge"])
    out["sel_yagis_puani"] = minmax(out["sel_yagis_gosterge"])
    out["sel_tasinma_puani"] = minmax(out["sel_tasinma_gosterge"])
    out["sel_puani"] = 0.5*out["sel_yagis_puani"] + 0.5*out["sel_tasinma_puani"]
    out["yangin_meteoroloji_puani"] = minmax(out["yangin_meteoroloji_gosterge"])
    out["yangin_gecmis_puani"] = minmax(out["yangin_gecmis_gosterge"])
    out["yangin_puani"] = 0.5*out["yangin_meteoroloji_puani"] + 0.5*out["yangin_gecmis_puani"]
    out["butunlesik_puan"] = (weights[0]*out["deprem_puani"] +
                              weights[1]*out["sel_puani"] +
                              weights[2]*out["yangin_puani"])
    return out

def demo_data():
    # Demonstration-only simulated values. Not official measurements or real risk scores.
    rng = np.random.default_rng(2026)
    n = len(PROVINCES)
    return pd.DataFrame({
        "il": PROVINCES,
        "deprem_gosterge": rng.uniform(5, 100, n),
        "sel_yagis_gosterge": rng.uniform(5, 100, n),
        "sel_tasinma_gosterge": rng.uniform(5, 100, n),
        "yangin_meteoroloji_gosterge": rng.uniform(5, 100, n),
        "yangin_gecmis_gosterge": rng.uniform(5, 100, n),
    })

st.title("📊 MATEMATİKLE KRİZ YÖNETİMİ")
st.caption("Türkiye geneli çoklu afet göstergeleri • Matematiksel analiz ve karşılaştırma aracı")
st.warning("Önemli: Bu ilk sürümdeki demo verileri tamamen yapay/simüle edilmiştir. Gerçek afet ölçümü, resmî risk haritası veya afet tahmini değildir. Gerçek sonuçlar için resmî kaynaklardan doğrulanmış veri yükleyin.")

with st.sidebar:
    st.header("Veri ve model ayarları")
    source = st.radio("Veri kaynağı", ["Demo verisi (simülasyon)", "Kendi CSV dosyamı yükle"])
    uploaded = None
    if source == "Kendi CSV dosyamı yükle":
        uploaded = st.file_uploader("CSV dosyası seç", type=["csv"])
    st.divider()
    st.subheader("Bütünleşik puan ağırlıkları")
    w_d = st.slider("Deprem ağırlığı", 0, 100, 40)
    w_s = st.slider("Sel/taşkın ağırlığı", 0, 100, 30)
    w_y = st.slider("Yangın ağırlığı", 0, 100, 30)
    st.caption("Ağırlıkların toplamı 100 olmalıdır.")
    st.divider()
    st.caption("Veri şablonu: uygulama paketindeki data/veri_sablonu_81_il.csv")

if source == "Demo verisi (simülasyon)":
    raw = demo_data()
else:
    if uploaded is None:
        st.info("Başlamak için CSV dosyanızı yükleyin. Örnek şablonu uygulama paketindeki data klasöründe bulabilirsiniz.")
        st.stop()
    try:
        raw = pd.read_csv(uploaded)
        raw.columns = [c.strip().lower() for c in raw.columns]
    except Exception as e:
        st.error(f"CSV okunamadı: {e}")
        st.stop()

missing = [c for c in REQUIRED if c not in raw.columns]
if missing:
    st.error("CSV dosyasında eksik sütunlar var: " + ", ".join(missing))
    st.code(",".join(REQUIRED))
    st.stop()

raw["il"] = raw["il"].astype(str).str.strip()
for c in REQUIRED[1:]:
    raw[c] = pd.to_numeric(raw[c], errors="coerce")

if raw[REQUIRED[1:]].isna().any().any():
    st.error("Sayısal sütunlarda boş veya geçersiz değer var. Lütfen tüm göstergeleri sayısal olarak doldurun.")
    st.stop()

if len(raw) == 0:
    st.error("CSV dosyasında veri bulunamadı.")
    st.stop()

if w_d + w_s + w_y != 100:
    st.error(f"Ağırlıkların toplamı şu anda {w_d+w_s+w_y}. Devam etmek için toplamı 100 yapın.")
    st.stop()

result = calculate(raw, (w_d/100, w_s/100, w_y/100))

def category(x):
    if x <= 20: return "Çok düşük"
    if x <= 40: return "Düşük"
    if x <= 60: return "Orta"
    if x <= 80: return "Yüksek"
    return "Çok yüksek"

result["kategori"] = result["butunlesik_puan"].apply(category)

tab1, tab2, tab3, tab4 = st.tabs(["Genel Bakış", "İl Analizi", "Karşılaştırma", "Yöntem ve Formüller"])

with tab1:
    st.subheader("Türkiye geneli gösterge paneli")
    a,b,c,d = st.columns(4)
    a.metric("Analiz edilen il/kayıt", f"{len(result)}")
    b.metric("Ortalama deprem puanı", f"{result.deprem_puani.mean():.1f}/100")
    c.metric("Ortalama sel puanı", f"{result.sel_puani.mean():.1f}/100")
    d.metric("Ortalama yangın puanı", f"{result.yangin_puani.mean():.1f}/100")
    st.caption("Puanlar, yüklenen veri kümesindeki minimum-maksimum değerlere göre göreli olarak 0-100 ölçeğine dönüştürülür.")
    fig = px.bar(result.sort_values("butunlesik_puan", ascending=False).head(15),
                 x="il", y="butunlesik_puan", color="kategori",
                 title="Bütünleşik gösterge puanı en yüksek 15 kayıt",
                 labels={"il":"İl","butunlesik_puan":"Göreli puan"})
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(result[["il","deprem_puani","sel_puani","yangin_puani","butunlesik_puan","kategori"]]
                 .sort_values("butunlesik_puan", ascending=False).round(2),
                 use_container_width=True, hide_index=True)

with tab2:
    st.subheader("Seçilen il / kayıt analizi")
    selected = st.selectbox("İl seçin", result["il"].tolist())
    row = result[result["il"] == selected].iloc[0]
    x,y,z = st.columns(3)
    x.metric("Deprem göstergesi", f"{row.deprem_puani:.1f}/100")
    y.metric("Sel/taşkın göstergesi", f"{row.sel_puani:.1f}/100")
    z.metric("Yangın göstergesi", f"{row.yangin_puani:.1f}/100")
    st.metric("Bütünleşik gösterge", f"{row.butunlesik_puan:.1f}/100", row.kategori)
    chart = pd.DataFrame({"Afet türü":["Deprem","Sel/taşkın","Orman yangını"],
                          "Puan":[row.deprem_puani,row.sel_puani,row.yangin_puani]})
    st.plotly_chart(px.bar(chart, x="Afet türü", y="Puan", range_y=[0,100],
                           title=f"{selected} – afet göstergeleri"), use_container_width=True)
    st.info("Bu puanlar yalnızca yüklenen göstergelerin göreli karşılaştırmasıdır; bir ilin mutlak afet olasılığını veya güvenliğini göstermez.")

with tab3:
    st.subheader("İki ili karşılaştırın")
    c1,c2 = st.columns(2)
    one = c1.selectbox("Birinci il", result["il"].tolist(), index=0)
    two = c2.selectbox("İkinci il", result["il"].tolist(), index=min(1,len(result)-1))
    compare = result[result["il"].isin([one,two])][["il","deprem_puani","sel_puani","yangin_puani","butunlesik_puan"]]
    long = compare.melt(id_vars="il", var_name="Gösterge", value_name="Puan")
    st.plotly_chart(px.bar(long, x="Gösterge", y="Puan", color="il", barmode="group",
                           title="İl bazında gösterge karşılaştırması"), use_container_width=True)
    st.dataframe(compare.round(2), use_container_width=True, hide_index=True)

with tab4:
    st.subheader("Matematiksel yöntem")
    st.markdown("""
**1. Min-max normalizasyonu**

\\[
X_{norm}=100\\times\\frac{X-X_{min}}{X_{max}-X_{min}}
\\]

Bu işlem farklı birimlerdeki göstergeleri 0-100 ölçeğine taşır. Tüm değerler aynıysa puan 50 atanır.

**2. Afet alt puanları**

- Deprem puanı = normalize edilmiş deprem göstergesi.
- Sel/taşkın puanı = 0,50 × normalize yağış göstergesi + 0,50 × normalize taşkın göstergesi.
- Yangın puanı = 0,50 × normalize meteorolojik gösterge + 0,50 × normalize geçmiş yangın göstergesi.

**3. Bütünleşik gösterge**

\\[
R=w_DD+w_SS+w_YY
\\]

Ağırlıkların toplamı 1 olmalıdır. Varsayılan ağırlıklar deprem %40, sel/taşkın %30 ve yangın %30'dur. Bunlar araştırmada test edilmesi gereken başlangıç varsayımlarıdır; bilimsel olarak doğrulanmış katsayılar değildir.
""")
    st.warning("Bu ilk sürümde regresyon, olasılık tahmini ve gerçek zamanlı afet uyarısı bulunmaz. Bunlar ancak uygun, doğrulanmış tarihsel veri ve bağımsız test yapıldıktan sonra eklenmelidir.")

st.divider()
st.subheader("Sonuçları dışa aktar")
csv = result.to_csv(index=False).encode("utf-8-sig")
st.download_button("Hesaplama sonuçlarını CSV olarak indir", data=csv,
                   file_name="afetmatematik_sonuclari.csv", mime="text/csv")
st.caption("MATEMATİKLE KRİZ YÖNETİMİ • Öğrenci araştırma prototipi • Resmî afet uyarı sistemi değildir.")
