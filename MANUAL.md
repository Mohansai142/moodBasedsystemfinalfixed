# Emotion-Aware Recommendation System

## 🎯 Overview

This Flask-based web application provides personalized content recommendations based on detected emotions and user intent using BERT analysis and integrates with Spotify and YouTube APIs.

## 📁 System Architecture

### **Backend (Flask)**
- **File**: `app.py`
- **Routes**: `/recommendations/<content_type>` with separate handlers
- **Emotion Detection**: ResNet50V2 + Attention mechanism
- **Intent Analysis**: BERT model for user intent classification
- **Music Integration**: Spotify API for personalized playlists
- **Video Integration**: YouTube Data API v3 for dynamic video search
- **Data Storage**: Uses pandas DataFrames for content management

### **Frontend (HTML Templates)**
- **Main Pages**: `home.html`, `detector.html`, `menu.html`
- **Content Pages**: `songs.html`, `videos.html`, `mudras.html`, `quotes.html`
- **Static Assets**: CSS files in `/static/css/` and `/static/css/pages/`
- **Responsive Design**: Mobile-friendly layouts with modern UI

## 🚀 Getting Started

### **1. Environment Setup**
```bash
# Install dependencies
pip install flask flask pandas spotipy requests torch torchvision transformers

# Set environment variables (Windows)
set YOUTUBE_API_KEY=your_youtube_api_key_here

# Set environment variables (Linux/Mac)
export YOUTUBE_API_KEY=your_youtube_api_key_here
```

### **2. Run Application**
```bash
cd /path/to/your/project
python app.py
```

### **3. Access URLs**
- **Home**: http://localhost:5000/
- **Detector**: http://localhost:5000/detector
- **Menu**: http://localhost:5000/menu?intent=calm
- **Songs**: http://localhost:5000/recommendations/songs?intent=focus
- **Videos**: http://localhost:5000/recommendations/videos?intent=energetic
- **Mudras**: http://localhost:5000/recommendations/mudras?intent=calm
- **Quotes**: http://localhost:5000/recommendations/quotes?intent=uplifting

## 🎨 Key Features

### **Emotion Detection Flow**
1. User runs emotion detection
2. System captures final emotion using ResNet50V2
3. BERT processes emotion + optional user text input
4. Intent classified into: calm, focus, energetic, uplifting, sad_comfort
5. Results stored in global variables for recommendation generation

### **Content Recommendation Flow**
1. Intent passed to content-specific routes
2. Each route generates appropriate content:
   - **Songs**: Spotify playlists based on intent
   - **Videos**: YouTube video search with embed links
   - **Mudras**: Static hand gesture recommendations
   - **Quotes**: Inspirational quotes with save/share functionality

### **UI Components**
- **Responsive Design**: Mobile-first approach with CSS Grid/Flexbox
- **Modern Styling**: Clean typography, subtle shadows, smooth transitions
- **Interactive Elements**: Hover effects, functional buttons
- **Accessibility**: Semantic HTML5 structure with proper ARIA labels

## 📚 Content Types

### **Music Integration**
- **Playlist Mapping**: Intent → Spotify playlist ID
- **Track Display**: Title, Artist, Album, Play button
- **Embedded Player**: Direct Spotify embed in web page

### **Video Integration**
- **Search API**: YouTube Data API v3 with intent-based queries
- **Video Display**: Title, embedded iframe with proper parameters
- **No Redirects**: Videos play directly in your site

### **Additional Features**
- **History Tracking**: LocalStorage for detection history
- **Save/Share**: JavaScript functionality for quote interactions
- **Error Handling**: Graceful fallbacks for API failures

## 🔧 Technical Implementation

### **Route Structure**
```python
@app.route('/recommendations/<content_type>')
def recommendations(content_type):
    intent = request.args.get("intent", "calm")
    
    if content_type == 'songs':
        return render_template('songs.html', data=get_songs_from_intent(intent))
    elif content_type == 'videos':
        return render_template('videos.html', data=get_youtube_videos(intent))
```

### **API Integration**
```python
def get_youtube_videos(intent, max_results=3):
    YOUTUBE_API_KEY = os.getenv("YOUTUBE_API_KEY")
    query = intent_keywords.get(intent, "motivational videos")
    
    response = requests.get(
        "https://www.googleapis.com/youtube/v3/search",
        params={
            "part": "snippet",
            "type": "video",
            "maxResults": max_results,
            "q": query,
            "key": YOUTUBE_API_KEY
        }
    )
    
    videos = []
    for item in response.json().get("items", []):
        video_id = item.get("id", {}).get("videoId")
        title = item.get("snippet", {}).get("title", "")
        videos.append({
            "title": title,
            "embed_link": f"https://www.youtube.com/embed/{video_id}"
        })
    
    return videos
```

## 🎨 Frontend Templates

### **Songs Page Structure**
```html
<div class="music-grid">
    {% for track in data.itertuples() %}
        <div class="music-item">
            <div class="spotify-embed">
                <iframe src="https://open.spotify.com/embed/track/{{ track.URL.split('/')[-1] }}"></iframe>
            </div>
            <div class="music-details">
                <h3>{{ track.Name }}</h3>
                <p>{{ track.Artist }} - {{ track.Album }}</p>
            </div>
        </div>
    {% endfor %}
</div>
```

### **Videos Page Structure**
```html
<div class="videos-grid">
    {% for video in data.itertuples() %}
        <div class="video-item">
            <div class="video-embed">
                <iframe src="{{ video.embed_link }}?rel=0&showinfo=0"></iframe>
            </div>
            <div class="video-info">
                <h3>{{ video.title }}</h3>
            </div>
        </div>
    {% endfor %}
</div>
```

## 🚀 Deployment Instructions

### **Production Setup**
1. **Environment Variables**: Set up in production environment
2. **Dependencies**: Install all required packages
3. **Testing**: Test all routes and API integrations
4. **Monitoring**: Check logs for API rate limits and errors

### **Troubleshooting**
- **Common Issues**: API key errors, network connectivity, CORS
- **Solutions**: Check API quota, verify environment variables, test endpoints individually

This comprehensive documentation provides complete setup and usage instructions for your Emotion-Aware Recommendation System!
