import google.generativeai as genai

genai.configure(api_key="AIzaSyAe18iiVdnNjHOuIptREjna6ev_ycrCk8M")

for m in genai.list_models():
    if 'generateContent' in m.supported_generation_methods:
        print(m.name)