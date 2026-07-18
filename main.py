import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline


class UniversityChatbotML:
    def __init__(self):
        self.course_name = "NLP"
        self.teacher = "دکتر پاکدامن"
        self.class_time = "دوشنبه ساعت ۸ تا ۱۰"
        self.exam_time = "۲۰ خرداد ۱۴۰۵"
        self.prerequisite = "هوش مصنوعی"
        self.units = "۳ واحد"

        self.confidence_threshold = 0.30

        self.training_questions = [
            # استاد
            "استاد درس NLP کیست",
            "مدرس NLP چه کسی است",
            "چه کسی NLP را تدریس می‌کند",
            "نام استاد درس NLP چیست",
            "استاد این درس چه کسی است",
            "مدرس این درس کیه",
            "استادش کیه",
            "کی این درس رو درس میده",

            # زمان کلاس
            "زمان کلاس NLP کی است",
            "کلاس NLP چه روزی برگزار می‌شود",
            "ساعت تشکیل کلاس NLP چیست",
            "NLP چه روزی کلاس دارد",
            "کلاس درس NLP چه ساعتی است",
            "ساعت کلاس NLP چیست",
            "کلاس NLP چه زمانی است",
            "کلاس چه ساعتی برگزار می‌شود",

            # زمان امتحان
            "تاریخ امتحان NLP چیست",
            "امتحان NLP چه زمانی است",
            "زمان آزمون پایان ترم NLP",
            "امتحان پایان ترم NLP کی برگزار می‌شود",
            "تاریخ آزمون درس NLP",
            "امتحان NLP کی است",
            "زمان امتحان NLP چیست",
            "تاریخ امتحان این درس چیست",

            # پیش‌نیاز
            "پیش نیاز NLP چیست",
            "قبل از NLP چه درسی باید پاس شود",
            "درس پیش نیاز NLP",
            "برای گرفتن NLP چه درسی لازم است",
            "پیشنیاز درس NLP چیست",

            # تعداد واحد
            "NLP چند واحد است",
            "تعداد واحد درس NLP",
            "واحد NLP چقدر است",
            "این درس چند واحد دارد",
            "درس NLP چند واحدی است",

            # حذف و اضافه
            "حذف و اضافه کی است",
            "زمان حذف و اضافه",
            "انتخاب واحد چه زمانی انجام می‌شود",
            "مهلت حذف و اضافه چه زمانی است",
            "حذف و اضافه دانشگاه کی شروع می‌شود",

            # شهریه
            "شهریه را از کجا پرداخت کنم",
            "پرداخت شهریه چگونه است",
            "سامانه مالی دانشگاه",
            "برای پرداخت شهریه به کجا مراجعه کنم",
            "شهریه دانشگاه را چطور پرداخت کنم"
        ]

        self.training_labels = [
            # استاد
            "teacher", "teacher", "teacher", "teacher",
            "teacher", "teacher", "teacher", "teacher",

            # زمان کلاس
            "class_time", "class_time", "class_time", "class_time",
            "class_time", "class_time", "class_time", "class_time",

            # زمان امتحان
            "exam_time", "exam_time", "exam_time", "exam_time",
            "exam_time", "exam_time", "exam_time", "exam_time",

            # پیش‌نیاز
            "prerequisite", "prerequisite", "prerequisite",
            "prerequisite", "prerequisite",

            # تعداد واحد
            "units", "units", "units", "units", "units",

            # حذف و اضافه
            "add_drop", "add_drop", "add_drop", "add_drop", "add_drop",

            # شهریه
            "tuition", "tuition", "tuition", "tuition", "tuition"
        ]

        self.model = Pipeline([
            (
                "tfidf",
                TfidfVectorizer(
                    preprocessor=self.preprocess_text,
                    ngram_range=(1, 2)
                )
            ),
            ("nb", MultinomialNB())
        ])

        self.model.fit(
            self.training_questions,
            self.training_labels
        )

    def preprocess_text(self, text):
        text = str(text).strip().lower()

        # یکسان‌سازی حروف فارسی و عربی
        text = text.replace("ي", "ی")
        text = text.replace("ك", "ک")

        # حذف نیم‌فاصله
        text = text.replace("‌", " ")

        # حذف علائم نگارشی
        text = re.sub(r"[؟?،,.!؛:()\[\]{}]", " ", text)

        # حذف فاصله‌های اضافی
        text = re.sub(r"\s+", " ", text)

        return text.strip()

    def detect_intent_by_keywords(self, question):
        """
        تشخیص مستقیم موضوع سؤال با کلمات کلیدی.
        این قسمت باعث افزایش دقت سؤال‌های واضح می‌شود.
        """
        text = self.preprocess_text(question)

        # استاد
        if any(word in text for word in [
            "استاد", "مدرس", "تدریس", "درس میده", "درس می دهد"
        ]):
            return "teacher"

        # زمان امتحان
        if any(word in text for word in [
            "امتحان", "آزمون", "پایان ترم"
        ]):
            return "exam_time"

        # زمان کلاس
        if "کلاس" in text and any(word in text for word in [
            "زمان", "ساعت", "روز", "چه زمانی",
            "چه ساعتی", "چه روزی", "کی"
        ]):
            return "class_time"

        # پیش‌نیاز
        if any(word in text for word in [
            "پیش نیاز", "پیشنیاز", "قبل از", "لازم است"
        ]):
            return "prerequisite"

        # تعداد واحد
        if "واحد" in text:
            return "units"

        # حذف و اضافه
        if any(word in text for word in [
            "حذف و اضافه", "انتخاب واحد"
        ]):
            return "add_drop"

        # شهریه
        if any(word in text for word in [
            "شهریه", "سامانه مالی", "پرداخت"
        ]):
            return "tuition"

        return None

    def create_response(self, intent):
        if intent == "teacher":
            return (
                f"استاد درس {self.course_name}، "
                f"{self.teacher} است."
            )

        if intent == "class_time":
            return (
                f"زمان تشکیل کلاس درس {self.course_name}: "
                f"{self.class_time} است."
            )

        if intent == "exam_time":
            return (
                f"زمان امتحان درس {self.course_name}: "
                f"{self.exam_time} است."
            )

        if intent == "prerequisite":
            return (
                f"پیش‌نیاز درس {self.course_name}، "
                f"درس {self.prerequisite} است."
            )

        if intent == "units":
            return (
                f"درس {self.course_name}، "
                f"{self.units} است."
            )

        if intent == "add_drop":
            return (
                "زمان حذف و اضافه در سال تحصیلی ۱۴۰۵ "
                "طبق تقویم آموزشی دانشگاه اعلام می‌شود."
            )

        if intent == "tuition":
            return (
                "پرداخت شهریه از طریق سامانه مالی "
                "دانشگاه انجام می‌شود."
            )

        return (
            "متوجه سوال شما نشدم. لطفاً سوال خود را "
            "واضح‌تر بپرسید یا از بخش راهنما استفاده کنید."
        )

    def get_response(self, question):
        question = self.preprocess_text(question)

        if question == "":
            return "لطفاً سوال خود را وارد کنید."

        if question == "راهنما":
            return self.help_message()

        # جلوگیری از پاسخ اشتباه به اعداد یا ورودی‌های نامعتبر
        if not re.search(r"[آ-یa-zA-Z]", question):
            return (
                "متوجه سوال شما نشدم. لطفاً یک سوال "
                "دانشگاهی وارد کنید."
            )

        # ابتدا تشخیص با کلمات کلیدی
        keyword_intent = self.detect_intent_by_keywords(question)

        if keyword_intent is not None:
            return self.create_response(keyword_intent)

        # در غیر این صورت استفاده از مدل یادگیری ماشین
        probabilities = self.model.predict_proba([question])[0]
        max_probability = probabilities.max()
        intent = self.model.classes_[probabilities.argmax()]

        if max_probability < self.confidence_threshold:
            return (
                "متوجه سوال شما نشدم. لطفاً سوال خود را "
                "واضح‌تر بپرسید یا از بخش راهنما استفاده کنید."
            )

        return self.create_response(intent)

    def help_message(self):
        return """
موضوعاتی که می‌توانید بپرسید:

1. استاد درس NLP کیست؟
2. زمان کلاس NLP چیست؟
3. امتحان NLP چه زمانی است؟
4. پیش‌نیاز NLP چیست؟
5. درس NLP چند واحد است؟
6. حذف و اضافه کی است؟
7. شهریه را از کجا پرداخت کنم؟
"""


def evaluate_chatbot():
    bot = UniversityChatbotML()

    test_cases = [
        ("استاد درس NLP کیست؟", "دکتر پاکدامن"),
        ("مدرس این درس کیه؟", "دکتر پاکدامن"),
        ("کلاس NLP چه روزی است؟", "دوشنبه"),
        ("ساعت کلاس NLP چیست؟", "۸ تا ۱۰"),
        ("امتحان NLP چه زمانی است؟", "۱۴۰۵"),
        ("پیش نیاز NLP چیست؟", "هوش مصنوعی"),
        ("NLP چند واحد است؟", "۳"),
        ("شهریه را از کجا پرداخت کنم؟", "سامانه مالی"),
        ("غذای سلف امروز چیست؟", "متوجه سوال شما نشدم")
    ]

    correct = 0

    print("\nنتایج ارزیابی:")
    print("-" * 60)

    for question, expected in test_cases:
        response = bot.get_response(question)

        if expected in response:
            correct += 1
            status = "درست"
        else:
            status = "نادرست"

        print("سوال:", question)
        print("پاسخ:", response)
        print("وضعیت:", status)
        print("-" * 60)

    total = len(test_cases)
    tsr = (correct / total) * 100

    print("\nTask Success Rate")
    print("=" * 60)
    print(f"تعداد کل سوالات: {total}")
    print(f"تعداد پاسخ‌های صحیح: {correct}")
    print(f"تعداد پاسخ‌های نادرست: {total - correct}")
    print(f"نرخ موفقیت: {tsr:.2f}%")
    print("=" * 60)


def run_chatbot():
    bot = UniversityChatbotML()

    print("=" * 60)
    print("چت‌بات دانشگاهی مبتنی بر TF-IDF و Naive Bayes")
    print("درس: NLP")
    print("استاد: دکتر پاکدامن")
    print("زمان کلاس: دوشنبه ساعت ۸ تا ۱۰")
    print("سال تحصیلی: ۱۴۰۵")
    print("=" * 60)
    print("برای راهنما بنویسید: راهنما")
    print("برای خروج بنویسید: خروج")
    print("=" * 60)

    while True:
        question = input("\nدانشجو: ")

        if bot.preprocess_text(question) == "خروج":
            print("چت‌بات: موفق باشید.")
            break

        response = bot.get_response(question)
        print("چت‌بات:", response)


def main():
    print("1) اجرای چت‌بات")
    print("2) اجرای ارزیابی Task Success Rate")

    choice = input("گزینه را انتخاب کنید: ").strip()

    if choice == "1":
        run_chatbot()

    elif choice == "2":
        evaluate_chatbot()

    else:
        print("گزینه نامعتبر است. لطفاً عدد 1 یا 2 را وارد کنید.")


if __name__ == "__main__":
    main()
