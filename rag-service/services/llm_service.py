import httpx
from typing import List, Dict, Optional
import logging
import json
import re
from config import settings

# Try to import HuggingFace service
try:
    from .huggingface_llm_service import HuggingFaceLLMService
    HF_AVAILABLE = True
except ImportError:
    HF_AVAILABLE = False

# Import circuit breaker
try:
    from .circuit_breaker import CircuitBreaker, CircuitBreakerError
    CIRCUIT_BREAKER_AVAILABLE = True
except ImportError:
    CIRCUIT_BREAKER_AVAILABLE = False
    CircuitBreaker = None
    CircuitBreakerError = Exception

logger = logging.getLogger(__name__)


class LLMService:
    """
    Unified LLM Service - supports both Ollama (local) and HuggingFace (cloud)
    
    Priority: HuggingFace (Qwen2.5-14B) if available, else Ollama
    """
    def __init__(self):
        self.ollama_url = settings.ollama_url
        self.ollama_model = settings.ollama_model
        
        # Initialize circuit breakers
        if CIRCUIT_BREAKER_AVAILABLE:
            self.hf_circuit_breaker = CircuitBreaker(
                failure_threshold=3,
                recovery_timeout=60,
                name="huggingface_llm"
            )
            self.ollama_circuit_breaker = CircuitBreaker(
                failure_threshold=5,
                recovery_timeout=30,
                name="ollama_llm"
            )
        else:
            self.hf_circuit_breaker = None
            self.ollama_circuit_breaker = None
        
        # Initialize HuggingFace if enabled and available
        self.use_hf = getattr(settings, 'use_huggingface_llm', True) and HF_AVAILABLE
        self.hf_service = None
        
        if self.use_hf:
            try:
                self.hf_service = HuggingFaceLLMService()
                logger.info(f"✅ LLM service initialized: HuggingFace {settings.huggingface_model} (primary)")
                logger.info(f"   Base URL: {settings.huggingface_base_url}")
                logger.info(f"   Fallback: Ollama {self.ollama_model}")
            except Exception as e:
                logger.error(f"❌ HuggingFace LLM initialization failed: {e}", exc_info=True)
                logger.warning(f"⚠️ Falling back to Ollama {self.ollama_model}")
                self.use_hf = False
                self.hf_service = None
        
        if not self.use_hf:
            logger.info(f"✅ LLM service initialized: Ollama {self.ollama_model}")
    
    # ==================== NEW: Generic generate() method for quiz generation ====================
    
    async def generate(
        self,
        prompt: str,
        temperature: float = 0.7,
        max_tokens: int = 2000,
        top_p: float = 0.9,
        top_k: int = 40,
        **kwargs
    ) -> str:
        """
        Generic LLM generation method for quiz/question generation
        
        Args:
            prompt: The prompt to send to LLM
            temperature: Sampling temperature (0-1)
            max_tokens: Maximum tokens to generate
            top_p: Nucleus sampling threshold
            top_k: Top-k sampling limit
        
        Returns:
            Generated text from LLM
        """
        try:
            logger.info(f"🤖 Calling LLM with prompt length: {len(prompt)}")
            
            # Use HuggingFace if available
            if self.use_hf and self.hf_service:
                try:
                    result = self.hf_service.generate(
                        prompt=prompt,
                        temperature=temperature,
                        max_tokens=max_tokens,
                        top_p=top_p,
                        top_k=top_k
                    )
                    
                    response_text = result.get("response", "")
                    logger.info(f"✅ HuggingFace returned {len(response_text)} chars")
                    return response_text
                    
                except Exception as e:
                    logger.warning(f"⚠️ HuggingFace failed, falling back to Ollama: {e}")
                    # Fall through to Ollama
            
            # Fallback to Ollama
            async with httpx.AsyncClient(timeout=120.0) as client:
                response = await client.post(
                    f"{self.ollama_url}/api/generate",
                    json={
                        "model": self.ollama_model,
                        "prompt": prompt,
                        "stream": False,
                        "options": {
                            "temperature": temperature,
                            "top_p": top_p,
                            "top_k": top_k,
                            "num_predict": max_tokens,
                            "repeat_penalty": 1.15,
                            "num_ctx": 8192
                        }
                    }
                )
                
                if response.status_code != 200:
                    logger.error(f"❌ Ollama returned status {response.status_code}")
                    logger.error(f"Response: {response.text}")
                    return ""
                
                result = response.json()
                answer = result.get("response", "")
                
                logger.info(f"✅ Ollama returned {len(answer)} chars, {result.get('eval_count', 0)} tokens")
                
                if not answer or not answer.strip():
                    logger.error("❌ Ollama returned empty response")
                    return ""
                
                return answer.strip()
        
        except httpx.TimeoutException:
            logger.error("❌ LLM request timed out after 120s")
            return ""
        except Exception as e:
            logger.error(f"❌ LLM generation failed: {e}", exc_info=True)
            return ""
    
    # ==================== RAG Answer Generation ====================
    
    async def generate_answer(
        self, 
        question: str, 
        contexts: List[Dict],
        conversation_memory: Optional[str] = None,
        text_sources: Optional[List[Dict]] = None,
        image_sources: Optional[List[Dict]] = None,
        use_cautious_prompt: bool = False
    ) -> Dict:
        """
        Generate answer with enhanced Arabic prompt and optional conversation memory
        
        Args:
            question: The user's current question
            contexts: Retrieved context chunks from RAG
            conversation_memory: Formatted string of recent conversation history
        """
        try:
            # Build rich context with better formatting
            if text_sources is None:
                text_sources = [ctx for ctx in contexts if ctx.get('type') not in ['full_page_image', 'extracted_image']]
            if image_sources is None:
                image_sources = [ctx for ctx in contexts if ctx.get('type') in ['full_page_image', 'extracted_image']]
            
            # DIAGNOSTIC: Show what LLM service receives
            print(f"\n{'='*80}")
            print(f"🔍 LLM SERVICE DIAGNOSTIC: Received {len(text_sources)} text sources")
            print(f"{'='*80}")
            for i, ctx in enumerate(text_sources[:10], 1):
                chunk_text = ctx.get('chunk_text', '')[:150]
                score = ctx.get('score', ctx.get('final_score', 0))
                chunk_id = ctx.get('chunk_id', 'N/A')
                print(f"{i}. Score={score:.3f}, ChunkID={chunk_id}")
                print(f"   Text: {chunk_text}")
                print()
            if len(text_sources) > 10:
                print(f"... and {len(text_sources) - 10} more sources")
            print(f"{'='*80}\n")
            
            context_text = ""
            
            # Add text sources (simplified format)
            if text_sources:
                context_text += f"\n## المصادر النصية ({len(text_sources)} مصدر):\n"
                for i, ctx in enumerate(text_sources, 1):
                    text = ctx.get('chunk_text', '')
                    score = ctx.get('score', ctx.get('final_score', 0))
                    file_id = ctx.get('file_id', 'N/A')
                    context_text += f"\n[مصدر {i}] (ملف {file_id}, الصلة: {score:.0%})\n{text}\n"
            
            # Add image sources (simplified format)
            if image_sources:
                context_text += "\n## الصور المرفقة:\n"
                for i, img in enumerate(image_sources, 1):
                    caption = img.get('chunk_text', img.get('caption', ''))
                    page = img.get('page_number', 'N/A')
                    context_text += f"\n[صورة {i}] (صفحة {page})\n{caption}\n"
            
            # Build memory section if available
            memory_section = ""
            if conversation_memory:
                memory_section = f"\n## المحادثة السابقة:\n{conversation_memory}\n"
            
            # Detect question language for consistent response language
            is_arabic_question = any('\u0600' <= c <= '\u06FF' for c in question)
            language_instruction = (
                "**CRITICAL: You MUST answer in Arabic (العربية) ONLY. Do NOT switch to English.**"
                if is_arabic_question
                else "**CRITICAL: You MUST answer in English ONLY. Do NOT switch to Arabic.**"
            )
            
            # Detect question type for prompt optimization
            question_lower = question.lower()
            is_comparison = any(kw in question_lower for kw in ["الفرق", "قارن", "المقارنة", "difference", "compare", "vs", "versus"])
            is_definition = any(kw in question_lower for kw in ["ما هو", "ما هي", "تعريف", "what is", "define"])
            is_process = any(kw in question_lower for kw in ["كيف", "how", "خطوات", "steps", "الطريقة"])
            is_enumeration = any(kw in question_lower for kw in ["اذكر", "عدد", "list", "أنواع", "types"])
            
            # OPTIMIZED PROMPT - Domain-agnostic, adapts to question type
            num_sources = len(text_sources) + len(image_sources) if image_sources else len(text_sources)
            
            # Build question-type-specific instructions
            type_instructions = ""
            if is_comparison:
                type_instructions = """
**للأسئلة المقارنة (الفرق بين X و Y):**
- نظم الإجابة كجدول مقارنة أو قائمة منظمة
- ابحث عن الفروقات الحاسمة (ما يوجد في أحدهما فقط)
- اذكر ما لا يوجد ("غياب X في Y") لأنه معيار تفريق مهم
- اربط المعلومات منطقياً: "بما أن X لديه خاصية A، فإن النتيجة هي B"
- استخدم جميع المصادر - قد يكون X في مصدر 1 و Y في مصدر 4
"""
            elif is_definition:
                type_instructions = """
**للأسئلة التعريفية (ما هو X؟):**
- ابدأ بتعريف موجز ودقيق
- ثم أضف التفاصيل والخصائص
- اذكر الأمثلة إن وجدت
"""
            elif is_process:
                type_instructions = """
**للأسئلة الإجرائية (كيف يتم X؟):**
- رتب الخطوات بشكل تسلسلي منطقي
- اربط كل خطوة بالتي تليها
- اذكر الشروط أو المتطلبات
"""
            elif is_enumeration:
                type_instructions = """
**للأسئلة القائمة (اذكر أنواع/أسباب X):**
- اجمع جميع العناصر من المصادر المختلفة
- نظمها بشكل منطقي (حسب الأهمية أو التصنيف)
- لا تكرر نفس العنصر
"""
            
            # Add cautious prompt modification for medium confidence
            cautious_note = ""
            if use_cautious_prompt:
                cautious_note = """
⚠️ **ملاحظة مهمة:**
المصادر المتاحة قد لا تحتوي على معلومات كاملة أو مباشرة عن السؤال. إذا كانت المعلومات غير كافية، اذكر ذلك بوضوح في بداية الإجابة.
"""
            
            prompt = f"""أنت مساعد ذكي متخصص في الإجابة على الأسئلة بناءً على المصادر المتاحة.

{language_instruction}

{memory_section}
📚 المصادر المتاحة ({num_sources} مصدر):
{context_text}

❓ السؤال: {question}

⚠️ قواعد الإجابة الأساسية:
{type_instructions}
{cautious_note}
**قواعد عامة:**
1. **اقرأ جميع المصادر بعناية** - هناك {num_sources} مصدر متاح
2. **ابحث عن المعلومات في جميع المصادر** - قد تكون المعلومات موزعة على عدة مصادر
3. استخدم المعلومات من المصادر أعلاه فقط - لا تضف من معرفتك
4. إذا كانت المصادر تتحدث عن موضوع مختلف عن السؤال، قل: "المصادر المتاحة لا تحتوي على معلومات عن [الموضوع المطلوب]"
5. استشهد بالمصادر: [مصدر 1] أو [صورة 2]
6. اربط المعلومات منطقياً (السبب → النتيجة)
7. إذا كانت المعلومات متناقضة، اذكر ذلك
8. ❌ لا تكتفِ بسرد المعلومات - قارن وحلل وربط!

✅ مثال جيد:
السؤال: قارن بين X و Y
المصادر: مصدر 1 يتحدث عن X، مصدر 4 يتحدث عن Y
الإجابة: "بناءً على المصادر المتاحة [مصدر 1] و [مصدر 4]: X هو... بينما Y هو..."

❌ مثال خاطئ:
الإجابة: "X هو..." ← لم يذكر Y أو المصادر!

💡 الإجابة:"""

            # Use HuggingFace if available, otherwise Ollama
            if self.use_hf and self.hf_service:
                try:
                    if self.hf_circuit_breaker:
                        result = await self.hf_circuit_breaker.call_async(
                            self._call_huggingface_async,
                            prompt, conversation_memory
                        )
                    else:
                        result = await self._call_huggingface_async(prompt, conversation_memory)
                    
                    return result
                except CircuitBreakerError as e:
                    logger.warning(f"⚠️ HuggingFace circuit breaker open, using Ollama: {e}")
                except Exception as e:
                    logger.warning(f"⚠️ HuggingFace LLM failed, falling back to Ollama: {e}")
        
            # Fallback to Ollama
            try:
                if self.ollama_circuit_breaker:
                    result = await self.ollama_circuit_breaker.call_async(
                        self._call_ollama_async,
                        prompt, conversation_memory
                    )
                else:
                    result = await self._call_ollama_async(prompt, conversation_memory)
                
                return result
            except CircuitBreakerError as e:
                logger.error(f"❌ Both HuggingFace and Ollama circuit breakers are open: {e}")
                raise Exception("LLM service unavailable - circuit breakers open")
        
        except Exception as e:
            logger.error(f"❌ LLM generation failed: {e}")
            raise
    
    async def _call_huggingface_async(self, prompt: str, conversation_memory: Optional[str]) -> Dict:
        """Call HuggingFace LLM (wrapped by circuit breaker) - async version"""
        result = self.hf_service.generate(
            prompt=prompt,
            temperature=0.1,
            max_tokens=2000,
            top_p=0.85,
            top_k=40
        )
        
        return {
            "answer": result["response"],
            "model": result["model"],
            "total_tokens": result["usage"]["total_tokens"],
            "prompt_tokens": result["usage"]["prompt_tokens"],
            "has_memory": bool(conversation_memory)
        }
    
    async def _call_ollama_async(self, prompt: str, conversation_memory: Optional[str]) -> Dict:
        """Call Ollama LLM (wrapped by circuit breaker) - async version"""
        async with httpx.AsyncClient(timeout=120.0) as client:
            response = await client.post(
                f"{self.ollama_url}/api/generate",
                json={
                    "model": self.ollama_model,
                    "prompt": prompt,
                    "stream": False,
                    "options": {
                        "temperature": 0.2,
                        "top_p": 0.85,
                        "top_k": 40,
                        "num_predict": 2000,
                        "repeat_penalty": 1.15,
                        "num_ctx": 8192
                    }
                }
            )
            response.raise_for_status()
            
            result = response.json()
            answer = result["response"]
            
            logger.info(f"✅ Answer generated via Ollama ({len(answer)} chars, {result.get('eval_count', 0)} tokens)")
            
            return {
                "answer": answer.strip(),
                "model": self.ollama_model,
                "total_tokens": result.get("eval_count", 0),
                "prompt_tokens": result.get("prompt_eval_count", 0),
                "has_memory": bool(conversation_memory)
            }
    
    def _call_ollama_sync(self, prompt: str, conversation_memory: Optional[str]) -> Dict:
        """Call Ollama LLM (wrapped by circuit breaker) - synchronous version for circuit breaker"""
        import asyncio
        try:
            loop = asyncio.get_event_loop()
            return loop.run_until_complete(self._call_ollama_async(prompt, conversation_memory))
        except RuntimeError:
            return asyncio.run(self._call_ollama_async(prompt, conversation_memory))
    
    # ==================== Helper Methods ====================
    
    def generate_follow_up_suggestions(
        self, 
        question: str, 
        answer: str,
        num_suggestions: int = 3
    ) -> List[str]:
        """Generate follow-up question suggestions based on the conversation"""
        try:
            prompt = f"""بناءً على السؤال والإجابة التالية، اقترح {num_suggestions} أسئلة متابعة قد يطرحها الطالب.

السؤال الأصلي: {question}

الإجابة: {answer[:500]}...

اكتب الأسئلة المقترحة فقط، كل سؤال في سطر منفصل:"""

            with httpx.Client(timeout=60.0) as client:
                response = client.post(
                    f"{self.ollama_url}/api/generate",
                    json={
                        "model": self.ollama_model,
                        "prompt": prompt,
                        "stream": False,
                        "options": {
                            "temperature": 0.7,
                            "num_predict": 200
                        }
                    }
                )
                response.raise_for_status()
                
                result = response.json()
                suggestions_text = result["response"].strip()
                
                suggestions = [
                    line.strip().lstrip("0123456789.-) ").strip()
                    for line in suggestions_text.split("\n")
                    if line.strip() and len(line.strip()) > 5
                ][:num_suggestions]
                
                return suggestions
        
        except Exception as e:
            logger.warning(f"⚠️ Failed to generate follow-up suggestions: {e}")
            return []
    
    def summarize_conversation(self, messages: List[Dict]) -> str:
        """Summarize a conversation for context compression"""
        try:
            conversation_text = "\n".join([
                f"{'الطالب' if m['role'] == 'user' else 'المساعد'}: {m['content'][:200]}"
                for m in messages
            ])
            
            prompt = f"""لخص المحادثة التالية في فقرة واحدة مختصرة تحتوي على النقاط الرئيسية:

{conversation_text}

الملخص:"""

            with httpx.Client(timeout=60.0) as client:
                response = client.post(
                    f"{self.ollama_url}/api/generate",
                    json={
                        "model": self.ollama_model,
                        "prompt": prompt,
                        "stream": False,
                        "options": {
                            "temperature": 0.3,
                            "num_predict": 200
                        }
                    }
                )
                response.raise_for_status()
                
                return response.json()["response"].strip()
        
        except Exception as e:
            logger.warning(f"⚠️ Failed to summarize conversation: {e}")
            return ""
    
    # ==================== Legacy Quiz Generation (kept for backward compatibility) ====================
    
    def generate_quiz(
        self,
        question: str,
        contexts: List[Dict],
        num_questions: int = 5,
        file_id: Optional[int] = None,
        file_name: Optional[str] = None
    ) -> Dict:
        """Legacy quiz generation method - kept for backward compatibility"""
        # This method is now deprecated in favor of the new quiz service
        # But kept here to avoid breaking existing code
        logger.warning("⚠️ Using legacy generate_quiz() - consider migrating to new quiz service")
        
        try:
            context_text = ""
            file_ids_seen = set()
            for i, ctx in enumerate(contexts):
                text = ctx['chunk_text']
                file_id = ctx.get('file_id', 'unknown')
                chunk_type = ctx.get('chunk_type', 'unknown')
                file_name = ctx.get('name', f'ملف {file_id}')
                
                if file_id not in file_ids_seen:
                    file_ids_seen.add(file_id)
                    context_text += f"\n\n=== محتوى من: {file_name} ({chunk_type}) ===\n"
                
                context_text += f"\n--- جزء {i+1} ---\n{text}"
            
            prompt = f"""أنت مساعد تعليمي متخصص في إنشاء اختبارات. أنشئ {num_questions} أسئلة اختيار من متعدد من المحتوى التالي:

{context_text}

الموضوع: {question}

أرجع JSON فقط بهذا الشكل:
{{
  "title": "عنوان الاختبار",
  "description": "وصف",
  "questions": [
    {{
      "question": "السؤال",
      "options": {{"a": "خيار أ", "b": "خيار ب", "c": "خيار ج", "d": "خيار د"}},
      "correct_answer": "a",
      "explanation": "الشرح"
    }}
  ]
}}"""

            with httpx.Client(timeout=120.0) as client:
                response = client.post(
                    f"{self.ollama_url}/api/generate",
                    json={
                        "model": self.ollama_model,
                        "prompt": prompt,
                        "stream": False,
                        "options": {
                            "temperature": 0.7,
                            "top_p": 0.9,
                            "top_k": 40,
                            "num_predict": 2000,
                            "repeat_penalty": 1.15
                        }
                    }
                )
                response.raise_for_status()
                
                result = response.json()
                quiz_text = result["response"].strip()
                
                json_match = re.search(r'\{.*\}', quiz_text, re.DOTALL)
                if json_match:
                    try:
                        quiz_json = json.loads(json_match.group())
                    except json.JSONDecodeError:
                        json_text = json_match.group()
                        json_text = re.sub(r',(\s*[}\]])', r'\1', json_text)
                        try:
                            quiz_json = json.loads(json_text)
                        except:
                            quiz_json = {
                                "title": f"اختبار حول: {question[:50]}",
                                "description": "اختبار تعليمي",
                                "questions": []
                            }
                else:
                    quiz_json = {
                        "title": f"اختبار حول: {question[:50]}",
                        "description": "اختبار تعليمي",
                        "questions": []
                    }
                
                return {
                    "quiz": quiz_json,
                    "model": self.ollama_model,
                    "total_tokens": result.get("eval_count", 0)
                }
        
        except Exception as e:
            logger.error(f"❌ Quiz generation failed: {e}", exc_info=True)
            return {
                "quiz": {
                    "title": f"اختبار حول: {question[:50]}",
                    "description": "حدث خطأ",
                    "questions": []
                },
                "error": str(e)
            }
