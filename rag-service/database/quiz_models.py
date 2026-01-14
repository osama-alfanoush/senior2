from sqlalchemy import Column, Integer, String, Float, Boolean, DateTime, Text, JSON, ForeignKey, Enum
from sqlalchemy.orm import relationship
from datetime import datetime
import enum

from database.base import Base


class QuizDifficultyEnum(str, enum.Enum):
    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"
    ADAPTIVE = "adaptive"


class QuizTypeEnum(str, enum.Enum):
    MCQ_ONLY = "mcq_only"
    TRUE_FALSE_ONLY = "true_false_only"
    SHORT_ANSWER_ONLY = "short_answer_only"
    MIXED = "mixed"


class QuizDB(Base):
    __tablename__ = "quizzes"
    
    id = Column(Integer, primary_key=True, index=True)
    title = Column(String(500), nullable=False)
    description = Column(Text, nullable=True)
    course_id = Column(Integer, nullable=False, index=True)
    file_id = Column(Integer, nullable=True, index=True)
    user_id = Column(Integer, nullable=False, index=True)
    
    difficulty = Column(Enum(QuizDifficultyEnum), nullable=False, index=True)
    quiz_type = Column(Enum(QuizTypeEnum), nullable=False)
    language = Column(String(10), nullable=False, default="ar")
    
    total_points = Column(Float, nullable=False, default=0)
    estimated_time_minutes = Column(Integer, nullable=False, default=0)
    time_limit_minutes = Column(Integer, nullable=True)
    
    config = Column(JSON, nullable=False)
    
    created_at = Column(DateTime, default=datetime.utcnow, index=True)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    questions = relationship("QuizQuestionDB", back_populates="quiz", cascade="all, delete-orphan")
    attempts = relationship("QuizAttemptDB", back_populates="quiz", cascade="all, delete-orphan")


class QuizQuestionDB(Base):
    __tablename__ = "quiz_questions"
    
    id = Column(Integer, primary_key=True, index=True)
    quiz_id = Column(Integer, ForeignKey("quizzes.id", ondelete="CASCADE"), nullable=False, index=True)
    
    question_number = Column(Integer, nullable=False)
    question_type = Column(String(50), nullable=False)
    question_text = Column(Text, nullable=False)
    
    options = Column(JSON, nullable=True)
    correct_answer = Column(Text, nullable=True)
    correct_answers = Column(JSON, nullable=True)
    
    explanation = Column(Text, nullable=True)
    hint = Column(Text, nullable=True)
    
    difficulty = Column(String(20), nullable=False)
    bloom_level = Column(String(50), nullable=True)
    points = Column(Float, nullable=False, default=1.0)
    estimated_time_seconds = Column(Integer, nullable=False, default=60)
    
    source_chunk_ids = Column(JSON, nullable=True)
    tags = Column(JSON, nullable=True)
    
    quiz = relationship("QuizDB", back_populates="questions")
    responses = relationship("QuestionResponseDB", back_populates="question")


class QuizAttemptDB(Base):
    __tablename__ = "quiz_attempts"
    
    id = Column(Integer, primary_key=True, index=True)
    quiz_id = Column(Integer, ForeignKey("quizzes.id", ondelete="CASCADE"), nullable=False, index=True)
    user_id = Column(Integer, nullable=False, index=True)
    
    total_score = Column(Float, nullable=False, default=0)
    max_score = Column(Float, nullable=False)
    percentage = Column(Float, nullable=False, default=0)
    grade = Column(String(10), nullable=True)
    passed = Column(Boolean, nullable=False, default=False)
    
    time_spent_seconds = Column(Integer, nullable=True)
    
    by_question_type = Column(JSON, nullable=True)
    by_difficulty = Column(JSON, nullable=True)
    by_bloom_level = Column(JSON, nullable=True)
    
    strengths = Column(JSON, nullable=True)
    areas_for_improvement = Column(JSON, nullable=True)
    recommended_topics = Column(JSON, nullable=True)
    
    submitted_at = Column(DateTime, default=datetime.utcnow, index=True)
    evaluated_at = Column(DateTime, nullable=True)
    
    quiz = relationship("QuizDB", back_populates="attempts")
    responses = relationship("QuestionResponseDB", back_populates="attempt")


class QuestionResponseDB(Base):
    __tablename__ = "question_responses"
    
    id = Column(Integer, primary_key=True, index=True)
    attempt_id = Column(Integer, ForeignKey("quiz_attempts.id", ondelete="CASCADE"), nullable=False, index=True)
    question_id = Column(Integer, ForeignKey("quiz_questions.id", ondelete="CASCADE"), nullable=False, index=True)
    
    student_answer = Column(Text, nullable=True)
    is_correct = Column(Boolean, nullable=False, default=False)
    points_earned = Column(Float, nullable=False, default=0)
    points_possible = Column(Float, nullable=False)
    
    feedback = Column(Text, nullable=True)
    explanation = Column(Text, nullable=True)
    
    attempt = relationship("QuizAttemptDB", back_populates="responses")
    question = relationship("QuizQuestionDB", back_populates="responses")
