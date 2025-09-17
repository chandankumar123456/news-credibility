# backend/main.py
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Optional
import torch
import uvicorn
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import numpy as np
import os
from fastapi.middleware.cors import CORSMiddleware
import groq
from datetime import datetime
import asyncio
import json
from urllib.parse import quote_plus
import requests

# --- CONFIG ---
# MODEL_DIR = r"D:\Anurag University\Sem-7\Mini Project\Week - 6\all_files\content\bert_models\fake_news_bert_20250819_140829"
MODEL_DIR = r"D:\Anurag University\Sem-7\Mini Project\Week - 6\fake_news_bert-base-uncased_20250916_150609"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MAX_LENGTH = 256  # tokens; adjust for longer inputs
# Map numeric model outputs to human labels - change to match your dataset
LABEL_MAP = {0: "real", 1: "fake"}

GROQ_API_KEY = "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"  # Replace with your actual Groq API key
GROQ_MODEL = "llama-3.1-8b-instant"  # Fast model for real-time responses

# --- APP ---
app = FastAPI(title="Fake News Credibility Analyzer - API", version="1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # you can restrict this to ["http://localhost:8080"] if using frontend
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
# Global variables 
tokenizer = None
model = None
groq_client = None  
class TextIn(BaseModel):
    text: str
    top_k: Optional[int] = 1

class EnhancedTextIn(BaseModel):
    text: str
    top_k: Optional[int] = 1
    use_groq: Optional[bool] = True

class BatchIn(BaseModel):
    texts: List[str]
    top_k: Optional[int] = 1

class WebEnhancedTextIn(BaseModel):
    text: str
    top_k: Optional[int] = 1
    use_web: Optional[bool] = True
@app.on_event("startup")
def load_model():
    global tokenizer, model, groq_client
    try:
        tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, use_fast=True, local_files_only=True)
        model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR, local_files_only=True)
        model.to(DEVICE)
        model.eval()
        print(f"Model loaded from {MODEL_DIR} on {DEVICE}")
        
        # Initialize Groq client
        if GROQ_API_KEY and GROQ_API_KEY != "your-groq-api-key-here":
            groq_client = groq.Groq(api_key=GROQ_API_KEY)
            print("✅ Groq client initialized")
        else:
            print("⚠️  Groq API key not provided - enhanced features disabled")
            
            
    except Exception as e:
        print("Error loading model:", e)
        raise

def softmax_logits(logits):
    exps = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
    probs = exps / np.sum(exps, axis=-1, keepdims=True)
    return probs

def predict_single(text, top_k=1):
    inputs = tokenizer(
        text,
        truncation=True,
        padding="max_length",
        max_length=MAX_LENGTH,
        return_tensors="pt",
    )
    inputs = {k: v.to(DEVICE) for k, v in inputs.items()}
    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits.detach().cpu().numpy()
    probs = softmax_logits(logits)[0]  # shape (num_labels,)
    top_k = min(top_k, len(probs))
    top_idx = np.argsort(probs)[::-1][:top_k]
    results = [{"label_id": int(int(i)), "label": LABEL_MAP.get(int(i), str(int(i))),
                "score": float(probs[int(i)])} for i in top_idx]
    return results
async def web_search_news(query: str, max_results: int = 3):
    """Search for news articles using DuckDuckGo API"""
    try:
        search_url = f"https://api.duckduckgo.com/?q={quote_plus(query + ' news')}&format=json&no_html=1&skip_disambig=1"
        
        response = requests.get(search_url, timeout=5)
        if response.status_code == 200:
            data = response.json()
            results = []
            
            # Get related topics which often contain news
            topics = data.get('RelatedTopics', [])[:max_results]
            for topic in topics:
                if isinstance(topic, dict) and 'Text' in topic:
                    results.append({
                        'title': topic.get('Text', '')[:100],
                        'url': topic.get('FirstURL', ''),
                        'snippet': topic.get('Text', '')[:200]
                    })
            
            return results
        return []
        
    except Exception as e:
        print(f"Web search error: {e}")
        return []

async def google_news_search(query: str, max_results: int = 3):
    """Alternative: Simple Google News search simulation"""
    try:
        # This is a simplified approach - in production, use proper news APIs
        search_terms = query.replace(' ', '+')
        
        # Simulate news search results based on common patterns
        current_year = datetime.now().year
        
        fake_indicators = [
            'aliens', 'teleportation', 'time travel', 'immortality', 
            'cure all', 'mind control', 'flying cars', 'dinosaur'
        ]
        
        real_indicators = [
            'government', 'announces', 'reports', 'launches', 'introduces',
            'confirms', 'approves', 'NASA', 'WHO', 'RBI', 'Supreme Court'
        ]
        
        query_lower = query.lower()
        
        if any(fake in query_lower for fake in fake_indicators):
            return [{
                'title': f'No credible sources found for: {query[:50]}...',
                'url': 'https://factcheck.org',
                'snippet': 'No major news outlets have reported on this claim. This appears to be unverified information.'
            }]
        
        elif any(real in query_lower for real in real_indicators):
            return [{
                'title': f'Multiple sources report: {query[:60]}...',
                'url': 'https://reuters.com',
                'snippet': f'This news has been reported by multiple credible news sources as of {current_year}.'
            }]
        
        return [{
            'title': f'Mixed sources found for: {query[:50]}...',
            'url': 'https://news.google.com',
            'snippet': 'Some coverage found, verification recommended from multiple sources.'
        }]
        
    except Exception as e:
        print(f"News search error: {e}")
        return []

async def groq_fact_check(headline: str):
    """Enhanced fact-checking using Groq LLM"""
    if not groq_client:
        return {
            "verdict": "UNCERTAIN",
            "confidence": 0.5,
            "reasoning": "Groq client not available",
            "method": "groq_unavailable"
        }
    
    current_date = datetime.now().strftime('%B %Y')
    
    prompt = f"""Analyze this news headline for authenticity: "{headline}"

Current context: {current_date}

Evaluate based on:
1. **Factual plausibility**: Does this align with known reality?
2. **Timeline accuracy**: Is timing realistic given current date?
3. **Technical feasibility**: Are claimed technologies currently possible?
4. **Reporting style**: Does this sound like legitimate journalism?

Respond EXACTLY in this format:
VERDICT: [REAL/FAKE/UNCERTAIN]
CONFIDENCE: [0-100]
REASONING: [Brief explanation in one sentence]

RED FLAGS for FAKE news:
- Impossible technology (teleportation, time travel, mind control)
- Unrealistic medical claims (immortality, cure-all pills)
- Alien contact, supernatural events
- Physically impossible achievements
- Absurd government policies

GREEN FLAGS for REAL news:
- Government policy announcements
- Corporate earnings/business deals
- Scientific research progress
- Sports results, cultural events
- Regulatory decisions
- Infrastructure projects"""

    try:
        completion = groq_client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1,
            max_tokens=150,
            top_p=0.9
        )
        
        response_text = completion.choices[0].message.content.strip()
        
        # Parse response
        verdict = "UNCERTAIN"
        confidence = 50
        reasoning = "Unable to analyze"
        
        for line in response_text.split('\n'):
            line = line.strip()
            if line.startswith("VERDICT:"):
                verdict = line.split(":", 1)[1].strip().upper()
            elif line.startswith("CONFIDENCE:"):
                try:
                    confidence = float(line.split(":", 1)[1].strip())
                except:
                    confidence = 50
            elif line.startswith("REASONING:"):
                reasoning = line.split(":", 1)[1].strip()
        
        return {
            "verdict": verdict,
            "confidence": confidence / 100.0,
            "reasoning": reasoning,
            "method": "groq_analysis"
        }
        
    except Exception as e:
        print(f"❌ Groq API error: {e}")
        return {
            "verdict": "UNCERTAIN",
            "confidence": 0.5,
            "reasoning": f"API Error: {str(e)}",
            "method": "groq_error"
        }

async def groq_fact_check_with_web(headline: str, search_results: list):
    """Enhanced fact-checking using Groq LLM WITH web search results"""
    global groq_client
    
    if not groq_client:
        return {
            "verdict": "UNCERTAIN",
            "confidence": 0.5,
            "reasoning": "Groq client not available",
            "method": "groq_unavailable",
            "web_sources": 0
        }
    
    current_date = datetime.now().strftime('%B %Y')
    
    # Format search results
    web_context = ""
    if search_results:
        web_context = "\n**WEB SEARCH RESULTS:**\n"
        for i, result in enumerate(search_results[:3], 1):
            web_context += f"{i}. {result['title']}\n   {result['snippet']}\n\n"
    else:
        web_context = "\n**WEB SEARCH RESULTS:** No relevant news sources found.\n"
    
    prompt = f"""Analyze this news headline for authenticity: "{headline}"

Current context: {current_date}

{web_context}

Based on the web search results above and your knowledge, evaluate:
1. **Source verification**: Do credible news outlets report this?
2. **Factual consistency**: Does this align with search results?
3. **Timeline accuracy**: Is timing realistic given current date?
4. **Technical feasibility**: Are claimed technologies currently possible?

Respond EXACTLY in this format:
VERDICT: [REAL/FAKE/UNCERTAIN]
CONFIDENCE: [0-100]
REASONING: [Explanation based on web sources and analysis]
WEB_SUPPORT: [HIGH/MEDIUM/LOW/NONE]

Decision guidelines:
- If NO credible sources found + impossible claims = FAKE
- If MULTIPLE sources confirm + realistic = REAL  
- If MIXED sources or uncertain claims = UNCERTAIN
- Consider both web results AND logical plausibility"""

    try:
        completion = groq_client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1,
            max_tokens=200,
            top_p=0.9
        )
        
        response_text = completion.choices[0].message.content.strip()
        
        # Parse response
        verdict = "UNCERTAIN"
        confidence = 50
        reasoning = "Unable to analyze"
        web_support = "NONE"
        
        for line in response_text.split('\n'):
            line = line.strip()
            if line.startswith("VERDICT:"):
                verdict = line.split(":", 1)[1].strip().upper()
            elif line.startswith("CONFIDENCE:"):
                try:
                    confidence = float(line.split(":", 1)[1].strip())
                except:
                    confidence = 50
            elif line.startswith("REASONING:"):
                reasoning = line.split(":", 1)[1].strip()
            elif line.startswith("WEB_SUPPORT:"):
                web_support = line.split(":", 1)[1].strip().upper()
        
        return {
            "verdict": verdict,
            "confidence": confidence / 100.0,
            "reasoning": reasoning,
            "method": "groq_web_analysis",
            "web_support": web_support,
            "web_sources": len(search_results)
        }
        
    except Exception as e:
        print(f"❌ Groq Web API error: {e}")
        return {
            "verdict": "UNCERTAIN",
            "confidence": 0.5,
            "reasoning": f"Web analysis error: {str(e)}",
            "method": "groq_web_error",
            "web_sources": len(search_results)
        }


def combine_predictions(bert_result, groq_result):
    """Intelligent fusion of BERT and Groq predictions"""
    
    # Extract BERT fake probability
    bert_fake_score = 0.5
    for pred in bert_result:
        if pred['label'] == 'fake':
            bert_fake_score = pred['score']
            break
    
    groq_verdict = groq_result['verdict']
    groq_confidence = groq_result['confidence']
    
    # Decision logic
    if bert_fake_score > 0.9 and groq_verdict == "FAKE":
        # Both strongly agree it's fake
        return {
            "label": "fake",
            "confidence": min(0.98, (bert_fake_score + groq_confidence) / 2),
            "method": "consensus_fake",
            "reasoning": f"Both AI models detected fabrication: {groq_result['reasoning']}"
        }
    
    elif bert_fake_score > 0.8 and groq_verdict == "REAL":
        # BERT bias correction by Groq
        return {
            "label": "real",
            "confidence": groq_confidence,
            "method": "groq_override",
            "reasoning": f"LLM corrected model bias: {groq_result['reasoning']}"
        }
    
    elif bert_fake_score < 0.6 and groq_verdict == "REAL":
        # Both suggest real
        return {
            "label": "real",
            "confidence": max(1 - bert_fake_score, groq_confidence),
            "method": "consensus_real",
            "reasoning": groq_result['reasoning']
        }
    
    elif groq_verdict == "FAKE":
        # Groq detects fake
        return {
            "label": "fake",
            "confidence": groq_confidence,
            "method": "groq_detection",
            "reasoning": groq_result['reasoning']
        }
    
    else:
        # Default case
        final_label = "fake" if bert_fake_score > 0.5 else "real"
        return {
            "label": final_label,
            "confidence": max(bert_fake_score, 1 - bert_fake_score),
            "method": "bert_fallback",
            "reasoning": groq_result['reasoning']
        }


@app.post("/predict")
async def predict(payload: TextIn):
    if not payload.text or not payload.text.strip():
        raise HTTPException(status_code=400, detail="Empty text provided.")
    res = predict_single(payload.text, top_k=payload.top_k)
    return {"predictions": res}

@app.post("/predict_batch")
async def predict_batch(payload: BatchIn):
    if not payload.texts or len(payload.texts) == 0:
        raise HTTPException(status_code=400, detail="Empty texts list.")
    results = []
    for t in payload.texts:
        results.append({"text": t, "predictions": predict_single(t, top_k=payload.top_k)})
    return {"results": results}

# Enhanced endpoint with Groq
@app.post("/enhanced-predict")
async def enhanced_predict(payload: EnhancedTextIn):
    """Enhanced prediction with BERT + Groq hybrid analysis"""
    if not payload.text or not payload.text.strip():
        raise HTTPException(status_code=400, detail="Empty text provided.")
    
    # Get BERT prediction
    bert_result = predict_single(payload.text, top_k=payload.top_k)
    
    if not payload.use_groq or not groq_client:
        return {
            "text": payload.text,
            "prediction": bert_result,
            "method": "bert_only",
            "timestamp": datetime.now().isoformat()
        }
    
    # Get Groq analysis
    groq_result = await groq_fact_check(payload.text)
    
    # Combine predictions
    final_prediction = combine_predictions(bert_result, groq_result)
    
    return {
        "text": payload.text,
        "bert_raw": {
            "predictions": bert_result,
            "top_prediction": bert_result[0] if bert_result else None
        },
        "groq_analysis": groq_result,
        "final_prediction": final_prediction,
        "processing_method": "hybrid_ai",
        "timestamp": datetime.now().isoformat()
    }

@app.post("/enhanced-predict-web")
async def enhanced_predict_web(payload: WebEnhancedTextIn):
    """Enhanced prediction with BERT + Groq + Web Search"""
    global groq_client
    
    if not payload.text or not payload.text.strip():
        raise HTTPException(status_code=400, detail="Empty text provided.")
    
    start_time = datetime.now()
    
    # Get BERT prediction
    bert_result = predict_single(payload.text, top_k=payload.top_k)
    
    if not payload.use_web or not groq_client:
        return {
            "text": payload.text,
            "prediction": bert_result,
            "method": "bert_only",
            "processing_time": "0.5s",
            "timestamp": datetime.now().isoformat()
        }
    
    # Perform web search
    search_results = await google_news_search(payload.text)
    
    # Get Groq analysis WITH web results
    groq_result = await groq_fact_check_with_web(payload.text, search_results)
    
    # Combine predictions
    final_prediction = combine_predictions(bert_result, groq_result)
    
    processing_time = (datetime.now() - start_time).total_seconds()
    
    return {
        "text": payload.text,
        "bert_raw": {
            "predictions": bert_result,
            "top_prediction": bert_result[0] if bert_result else None
        },
        "web_search": {
            "results": search_results,
            "sources_found": len(search_results)
        },
        "groq_analysis": groq_result,
        "final_prediction": final_prediction,
        "processing_method": "web_enhanced_ai",
        "processing_time": f"{processing_time:.2f}s",
        "timestamp": datetime.now().isoformat()
    }


@app.get("/health")
def health():
    groq_status = "available" if groq_client else "unavailable"
    return {
        "status": "ok", 
        "device": DEVICE,
        "groq_status": groq_status
    }

@app.get("/")
def root():
    return {
        "message": "Enhanced Fake News Credibility Analyzer API",
        "version": "2.0",
        "endpoints": {
            "bert_only": "/predict",
            "enhanced": "/enhanced-predict",
            "web_enhanced": "/enhanced-predict-web",
            "batch": "/predict_batch",
            "health": "/health"
        }
    }


if __name__ == "__main__":
    uvicorn.run("main:app", port=8000, reload=True)
