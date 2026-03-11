import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
	page_title = "classificasi fotografi",
	page_icon = ":tangerine:" 
)

model = joblib.load("fadhil2.joblib")

st.title(":tangerine: Belajar klasifikasi fotografi")
st.markdown("aplikasi untuk memprediksi kualitas hasil foto")

iso = st.slider("Iso", 100, 6400, 1000)	
shutter_speed = st.selectbox("shutter speed", ["1/8000","1/6000","1/5000","1/4000","1/3200","1/2500","1/2000","1/1600","1/1500","1/1200","1/1000","1/800","1/600","1/500","1/400","1/300","1/250","1/200","1/150","1/125","1/100","1/80","1/60","1/50","1/40","1/30","1/25","1/20","1/15","1/10","1/8","1/5"])	
aperture = st.slider("aperture", 2.8, 22.0, 8.0)	
brightness = st.slider("brightness", 15, 99, 50)	
contrast = st.slider("contrast", 10, 95, 40)	
waktu_pengambilan = st.selectbox("waktu pengambilan", ["Siang","Malam","Sore","Pagi"])	
lokasi = st.selectbox ("lokasi", ["Lainnya","Indoor","Perkotaan","Alam","Fasilitas_Umum"])

if st.button("prediksi", type="primary"):
	data_baru = pd.DataFrame([[iso,shutter_speed,aperture,brightness,contrast,waktu_pengambilan,lokasi]], columns=["iso","shutter_speed","aperture","brightness","contrast","waktu_pengambilan","lokasi"])
	prediksi = model.predict(data_baru)[0]
	presentase = max(model.predict_proba(data_baru)[0])
	st.success(f"model memprediksi **{prediksi}** dengan tingkat keyakinan {presentase*100:.2f}%")
	st.snow()

st.divider()
st.caption("dibuat oleh photografer **@fm_visual**")