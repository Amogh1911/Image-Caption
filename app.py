import os
import uuid
from datetime import datetime
from flask import Flask, request, render_template, redirect, url_for
from infer_image import describe_image_topk, is_model_loaded

app = Flask(__name__)
UPLOAD_DIR = os.path.join('static', 'uploads')
recent_items = []
favorite_items = []
MAX_RECENT = 8


def apply_style(caption, style):
    text = caption.strip()
    if not text:
        return text
    if style == 'professional':
        return f"This image depicts {text}."
    if style == 'instagram':
        return f"{text} #photooftheday #aivision"
    if style == 'seo':
        return f"{text} | image caption, visual description, ai generated"
    return text


@app.route('/', methods=['GET', 'POST'])
def home():
    selected_image = None
    top_captions = []
    selected_style = 'casual'
    error = None
    model_was_loaded = is_model_loaded()
    os.makedirs(UPLOAD_DIR, exist_ok=True)

    if request.method == 'POST':
        action = request.form.get('action')
        if action == 'clear_history':
            recent_items.clear()
        elif action == 'clear_favorites':
            favorite_items.clear()
        elif action == 'save_favorite':
            fav_caption = request.form.get('favorite_caption', '').strip()
            fav_image = request.form.get('favorite_image', '').strip()
            if fav_caption:
                favorite_items.insert(0, {
                    'caption': fav_caption,
                    'image': fav_image,
                    'time': datetime.now().strftime('%I:%M %p')
                })
                del favorite_items[MAX_RECENT:]
            return redirect(url_for('home'))
        else:
            selected_style = request.form.get('style', 'casual')
            if 'image' not in request.files:
                error = 'Select an image file to upload.'
            else:
                img = request.files['image']
                if img.filename == '':
                    error = 'Select an image file to upload.'
                else:
                    ext = os.path.splitext(img.filename)[1].lower() or '.jpg'
                    filename = f"{uuid.uuid4().hex}{ext}"
                    filepath = os.path.join(UPLOAD_DIR, filename)
                    img.save(filepath)
                    selected_image = '/' + filepath.replace('\\', '/')
                    try:
                        generated = describe_image_topk(filepath, top_k=3)
                        top_captions = [apply_style(item, selected_style) for item in generated]
                        recent_items.insert(0, {
                            'caption': top_captions[0],
                            'all': top_captions,
                            'image': selected_image,
                            'style': selected_style,
                            'time': datetime.now().strftime('%I:%M %p')
                        })
                        del recent_items[MAX_RECENT:]
                    except Exception as exc:
                        error = f'Inference error: {exc}'

    return render_template(
        'index.html',
        selected_image=selected_image,
        top_captions=top_captions,
        selected_style=selected_style,
        error=error,
        recent_captions=recent_items,
        favorite_captions=favorite_items,
        model_loading=not model_was_loaded
    )

if __name__ == '__main__':
    app.run(debug=False, use_reloader=False, port=5001)
