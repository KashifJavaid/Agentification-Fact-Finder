import os
import sys
import asyncio
from PySide6 import QtWidgets, QtCore
from dotenv import load_dotenv

# Add the project root to Python path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from src.core.deep_research_system import build_lead_agent, _run_phase3_parallel
from agents import Runner
from src.core.providers import get_available_models_with_structured_output, get_available_providers, get_default_model, get_provider_display_name, ModelConfig, ProviderType

load_dotenv()

# Set optimal defaults for professional research (matching web app)
if "DEPTH" not in os.environ:
	os.environ["DEPTH"] = "4"
if "INSTRUCTION_STYLE" not in os.environ:
	os.environ["INSTRUCTION_STYLE"] = "conversational"
if "MODEL_TEMPERATURE" not in os.environ:
	os.environ["MODEL_TEMPERATURE"] = "0.3"
if "MODEL_MAX_TOKENS" not in os.environ:
	os.environ["MODEL_MAX_TOKENS"] = "800"
if "PROFILE_NAME" not in os.environ:
	os.environ["PROFILE_NAME"] = "Ali"
if "PROFILE_CITY" not in os.environ:
	os.environ["PROFILE_CITY"] = "Lahore"
if "PROFILE_TOPIC" not in os.environ:
	os.environ["PROFILE_TOPIC"] = "AI"


class Signals(QtCore.QObject):
	status = QtCore.Signal(str)
	output = QtCore.Signal(str)
	thinking = QtCore.Signal(str)
	running = QtCore.Signal(bool)
	error = QtCore.Signal(str)
	append_history = QtCore.Signal(str, str)
	save_report = QtCore.Signal(str)


class MainWindow(QtWidgets.QWidget):
	def __init__(self):
		super().__init__()
		self.setWindowTitle("Agentification Fact Finder")
		self.resize(1200, 1000)
		self.sig = Signals()
		self.history: list[dict[str, str]] = []
		self._build_ui()
		self._wire_signals()

	def _build_ui(self):
		layout = QtWidgets.QVBoxLayout(self)

		# Optimal defaults info (matching web app)
		info_label = QtWidgets.QLabel("🚀 Optimized for professional research with all advanced features enabled")
		info_label.setStyleSheet("background-color: #d1ecf1; padding: 8px; border-radius: 4px; color: #0c5460;")
		layout.addWidget(info_label)

		# Create main tab widget
		self.tab_widget = QtWidgets.QTabWidget()
		layout.addWidget(self.tab_widget)

		# Create tabs
		self._create_settings_tab()
		self._create_thinking_tab()
		self._create_response_tab()
		self._create_personal_tab()

		# Question input (always visible)
		self.question_edit = QtWidgets.QPlainTextEdit()
		self.question_edit.setPlaceholderText("Enter your research question…")
		self.question_edit.setPlainText(os.getenv("DEMO_QUESTION", "What is renewable energy?"))
		self.question_edit.setFixedHeight(100)
		layout.addWidget(self.question_edit)

		# Run button and download button row
		button_row = QtWidgets.QHBoxLayout()
		self.run_btn = QtWidgets.QPushButton("Run Research")
		self.run_btn.clicked.connect(self.on_run)
		self.download_btn = QtWidgets.QPushButton("Download Report")
		self.download_btn.clicked.connect(self.on_download)
		self.download_btn.setEnabled(False)  # Disabled until report is generated
		button_row.addWidget(self.run_btn)
		button_row.addWidget(self.download_btn)
		layout.addLayout(button_row)

		# Follow-up section
		follow_group = QtWidgets.QGroupBox("Ask a follow-up")
		follow_layout = QtWidgets.QHBoxLayout(follow_group)
		self.follow_edit = QtWidgets.QLineEdit()
		self.follow_edit.setPlaceholderText("Your follow-up question")
		self.follow_btn = QtWidgets.QPushButton("Ask")
		self.follow_btn.clicked.connect(self.on_follow)
		follow_layout.addWidget(self.follow_edit)
		follow_layout.addWidget(self.follow_btn)
		layout.addWidget(follow_group)

	def _create_settings_tab(self):
		"""Create the settings and configuration tab."""
		settings_tab = QtWidgets.QWidget()
		layout = QtWidgets.QVBoxLayout(settings_tab)
		
		form = QtWidgets.QFormLayout()
		
		# Provider selection
		self.provider_combo = QtWidgets.QComboBox()
		self._populate_providers()
		
		# Model selection
		self.model_combo = QtWidgets.QComboBox()
		self._populate_models()
		
		# Connect provider change to model update
		self.provider_combo.currentTextChanged.connect(self._on_provider_changed)
		
		self.temp_spin = QtWidgets.QDoubleSpinBox()
		self.temp_spin.setRange(0.0, 1.0)
		self.temp_spin.setSingleStep(0.1)
		self.temp_spin.setValue(float(os.getenv("MODEL_TEMPERATURE", "0.3")))
		self.tokens_spin = QtWidgets.QSpinBox()
		self.tokens_spin.setRange(1, 8000)
		self.tokens_spin.setValue(int(os.getenv("MODEL_MAX_TOKENS", "800")))

		# Enable all advanced features by default (matching web app)
		self.parallel_chk = QtWidgets.QCheckBox("Parallel tool calls")
		self.parallel_chk.setChecked(True)  # Always enabled for optimal performance
		self.parallel_chk.setEnabled(False)  # Disable to prevent changes
		self.multi_chk = QtWidgets.QCheckBox("Team mode (multi-agent)")  
		self.multi_chk.setChecked(True)  # Always enabled for best research
		self.multi_chk.setEnabled(False)  # Disable to prevent changes
		self.plan_chk = QtWidgets.QCheckBox("Planning + parallel search")
		self.plan_chk.setChecked(True)  # Always enabled
		self.plan_chk.setEnabled(False)  # Disable to prevent changes
		self.p4_chk = QtWidgets.QCheckBox("Evidence, quality, conflicts, citations")
		self.p4_chk.setChecked(True)  # Always enabled
		self.p4_chk.setEnabled(False)  # Disable to prevent changes

		form.addRow("Provider", self.provider_combo)
		form.addRow("Model", self.model_combo)
		form.addRow("Temperature", self.temp_spin)
		form.addRow("Max tokens", self.tokens_spin)
		form.addRow(self.parallel_chk)
		form.addRow(self.multi_chk)
		form.addRow(self.plan_chk)
		form.addRow(self.p4_chk)
		
		# Provider status label (matching web app)
		self.provider_status_label = QtWidgets.QLabel()
		self.provider_status_label.setStyleSheet("font-style: italic; color: #666;")
		form.addRow(self.provider_status_label)
		self._update_provider_status()
		
		layout.addLayout(form)
		layout.addStretch()  # Add stretch to push content to top
		
		self.tab_widget.addTab(settings_tab, "⚙️ Settings")

	def _create_thinking_tab(self):
		"""Create the thinking process tab to show agent reasoning."""
		thinking_tab = QtWidgets.QWidget()
		layout = QtWidgets.QVBoxLayout(thinking_tab)
		
		# Thinking process view
		thinking_label = QtWidgets.QLabel("🧠 Agent Thinking Process")
		thinking_label.setStyleSheet("font-weight: bold; font-size: 14px; margin: 5px;")
		layout.addWidget(thinking_label)
		
		self.thinking_view = QtWidgets.QPlainTextEdit()
		self.thinking_view.setReadOnly(True)
		self.thinking_view.setPlaceholderText("Agent thinking process will appear here during research...")
		layout.addWidget(self.thinking_view)
		
		self.tab_widget.addTab(thinking_tab, "🧠 Thinking")

	def _create_response_tab(self):
		"""Create the response tab to show final outputs."""
		response_tab = QtWidgets.QWidget()
		layout = QtWidgets.QVBoxLayout(response_tab)
		
		# Response view
		response_label = QtWidgets.QLabel("📋 Research Results")
		response_label.setStyleSheet("font-weight: bold; font-size: 14px; margin: 5px;")
		layout.addWidget(response_label)
		
		self.output_view = QtWidgets.QPlainTextEdit()
		self.output_view.setReadOnly(True)
		self.output_view.setPlaceholderText("Research results will appear here...")
		layout.addWidget(self.output_view)
		
		self.tab_widget.addTab(response_tab, "📋 Response")

	def _create_personal_tab(self):
		"""Create the personal information and history tab."""
		personal_tab = QtWidgets.QWidget()
		layout = QtWidgets.QVBoxLayout(personal_tab)
		
		# Personalization section
		personalization_group = QtWidgets.QGroupBox("👤 Your Profile")
		pers_layout = QtWidgets.QFormLayout(personalization_group)
		
		self.profile_name_edit = QtWidgets.QLineEdit()
		self.profile_name_edit.setText(os.getenv("PROFILE_NAME", "Ali"))
		self.profile_city_edit = QtWidgets.QLineEdit()
		self.profile_city_edit.setText(os.getenv("PROFILE_CITY", "Lahore"))
		self.profile_topic_edit = QtWidgets.QLineEdit()
		self.profile_topic_edit.setText(os.getenv("PROFILE_TOPIC", "AI"))
		
		pers_layout.addRow("Your name", self.profile_name_edit)
		pers_layout.addRow("Your city", self.profile_city_edit)
		pers_layout.addRow("Your interests / topic", self.profile_topic_edit)
		
		layout.addWidget(personalization_group)
		
		# Conversation History
		history_group = QtWidgets.QGroupBox("📚 Conversation History")
		history_layout = QtWidgets.QVBoxLayout(history_group)
		self.history_view = QtWidgets.QPlainTextEdit()
		self.history_view.setReadOnly(True)
		self.history_view.setPlaceholderText("Your conversation history will appear here...")
		history_layout.addWidget(self.history_view)
		layout.addWidget(history_group)
		
		self.tab_widget.addTab(personal_tab, "👤 Personal")

	def _wire_signals(self):
		self.sig.thinking.connect(self.thinking_view.appendPlainText)
		self.sig.output.connect(self.output_view.setPlainText)
		self.sig.running.connect(self._set_running)
		self.sig.error.connect(self._show_error)
		self.sig.append_history.connect(self._append_history)
		self.sig.save_report.connect(self._enable_download)

	def _set_running(self, is_running: bool):
		self.run_btn.setEnabled(not is_running)
		self.follow_btn.setEnabled(not is_running)
		if is_running:
			self.thinking_view.setPlainText("🚀 Starting Agentification Fact Finder...\n")
			self.output_view.setPlainText("")
			self.download_btn.setEnabled(False)
			# Switch to thinking tab when research starts
			self.tab_widget.setCurrentIndex(1)

	def _show_error(self, msg: str):
		QtWidgets.QMessageBox.critical(self, "Error", msg)
		self.sig.running.emit(False)

	def _append_history(self, q: str, a: str):
		self.history.append({"question": q, "answer": a})
		# Format history like web app
		history_text = ""
		for i, turn in enumerate(self.history, start=1):
			history_text += f"Q{i}: {turn['question']}\n"
			history_text += f"A{i}: {turn['answer']}\n\n"
		self.history_view.setPlainText(history_text)

	def _enable_download(self, report_text: str):
		self.current_report = report_text
		self.download_btn.setEnabled(True)

	def _update_provider_status(self):
		"""Update provider status label based on selected provider."""
		if hasattr(self, 'provider_combo'):
			current_provider = self.provider_combo.currentData()
			if current_provider == ProviderType.OPENAI:
				self.provider_status_label.setText("Using OpenAI API")
			elif current_provider == ProviderType.ANTHROPIC:
				self.provider_status_label.setText("Using Anthropic API (Note: Currently requires OpenAI-compatible wrapper)")
			elif current_provider == ProviderType.GOOGLE:
				self.provider_status_label.setText("Using Google AI API (Note: Currently requires OpenAI-compatible wrapper)")
			elif current_provider == ProviderType.AZURE:
				self.provider_status_label.setText("Using Azure OpenAI API")
			else:
				self.provider_status_label.setText("")

	def on_download(self):
		"""Download the current report as a text file."""
		if hasattr(self, 'current_report') and self.current_report:
			file_path, _ = QtWidgets.QFileDialog.getSaveFileName(
				self, 
				"Save Research Report", 
				"research_report.txt", 
				"Text Files (*.txt);;All Files (*)"
			)
			if file_path:
				try:
					with open(file_path, 'w', encoding='utf-8') as f:
						f.write(self.current_report)
					QtWidgets.QMessageBox.information(self, "Success", f"Report saved to {file_path}")
				except Exception as e:
					QtWidgets.QMessageBox.critical(self, "Error", f"Failed to save report: {str(e)}")

	def _populate_providers(self):
		"""Populate the provider combo box with available providers."""
		self.provider_combo.clear()
		available_providers = get_available_providers()
		
		if not available_providers:
			self.provider_combo.addItem("No providers configured")
			self.provider_combo.setEnabled(False)
			return
		
		for provider in available_providers:
			display_name = get_provider_display_name(provider)
			self.provider_combo.addItem(display_name, provider)
		
		# Set current selection based on default model
		default_model = get_default_model()
		for i in range(self.provider_combo.count()):
			provider_data = self.provider_combo.itemData(i)
			if provider_data == default_model.provider:
				self.provider_combo.setCurrentIndex(i)
				break

	def _populate_models(self):
		"""Populate the model combo box based on selected provider."""
		self.model_combo.clear()
		available_models = get_available_models_with_structured_output()
		
		if not available_models:
			self.model_combo.addItem("No models available")
			self.model_combo.setEnabled(False)
			return
		
		# If a provider is selected, filter models
		current_provider = self.provider_combo.currentData()
		if current_provider:
			available_models = [m for m in available_models if m.provider == current_provider]
		
		for model in available_models:
			display_text = f"{model.name} ({model.id})"
			self.model_combo.addItem(display_text, model)
		
		# Set current selection based on default or environment
		current_model_id = os.getenv("AI_MODEL")
		if current_model_id:
			for i in range(self.model_combo.count()):
				model_data = self.model_combo.itemData(i)
				if model_data and model_data.id == current_model_id:
					self.model_combo.setCurrentIndex(i)
					break
		elif available_models:
			# Select the first available model
			self.model_combo.setCurrentIndex(0)

	def _on_provider_changed(self):
		"""Handle provider selection change."""
		self._populate_models()
		self._update_provider_status()

	def _apply_env(self):
		# Set selected model
		selected_model = self.model_combo.currentData()
		if selected_model:
			os.environ["AI_MODEL"] = selected_model.id
		
		# Apply model settings
		os.environ["MODEL_TEMPERATURE"] = str(self.temp_spin.value())
		os.environ["MODEL_MAX_TOKENS"] = str(self.tokens_spin.value())
		
		# Apply optimal settings (matching web app)
		os.environ["PARALLEL_TOOL_CALLS"] = "true"  # Always enabled
		os.environ["TEAM_MODE"] = "true"  # Always enabled
		os.environ["PLANNING_ENABLED"] = "true"  # Always enabled
		os.environ["EVIDENCE_ENABLED"] = "true"  # Always enabled
		os.environ["INSTRUCTION_STYLE"] = "conversational"
		os.environ["DEPTH"] = "4"
		
		# Apply personalization settings
		os.environ["PROFILE_NAME"] = self.profile_name_edit.text()
		os.environ["PROFILE_CITY"] = self.profile_city_edit.text()
		os.environ["PROFILE_TOPIC"] = self.profile_topic_edit.text()

	def _run_question(self, q: str):
		self.sig.running.emit(True)

		def worker():
			try:
				# Build context with personalization (matching web app)
				context = {
					"user_profile": {
						"name": self.profile_name_edit.text(),
						"city": self.profile_city_edit.text(),
						"topic": self.profile_topic_edit.text()
					},
					"last_input": q,
					"history": self.history
				}
				
				# Add optimal planning configuration (matching web app)
				plan_hints = {
					"axes": ["productivity", "employee satisfaction", "benefits", "risks", "costs", "adoption rates", "trends"],
					"stakeholders": ["employees", "managers", "executives", "customers"],
					"geos": ["Global", "US", "UK", "EU", "APAC"],
					"metric_hints": ["ROI", "efficiency", "satisfaction scores", "retention rates"],
					"domain_hints": ["site:.gov", "site:.edu", "site:.org"],
					"target_tasks": 8,
				}
				context["plan_hints"] = plan_hints
				
				# Always use advanced pipeline (matching web app optimal configuration)
				def thinking_callback(msg: str):
					self.sig.thinking.emit(f"💭 {msg}")
				
				final = asyncio.run(_run_phase3_parallel(q, context, status_callback=thinking_callback))
				
				# Switch to response tab and show results
				self.sig.output.emit(f"### Final Answer\n\n{final}")
				self.sig.append_history.emit(q, final)
				self.sig.save_report.emit(final)  # Enable download button
				self.sig.running.emit(False)
				
				# Switch to response tab when complete
				QtCore.QTimer.singleShot(100, lambda: self.tab_widget.setCurrentIndex(2))
			except Exception as e:
				import traceback
				self.sig.error.emit(f"{e}\n\n" + traceback.format_exc())

		QtCore.QThreadPool.globalInstance().start(_FuncRunnable(worker))

	def on_run(self):
		self._apply_env()
		q = self.question_edit.toPlainText().strip()
		if not q:
			return
		self._run_question(q)

	def on_follow(self):
		self._apply_env()
		q = self.follow_edit.text().strip()
		if not q:
			return
		
		# Add contextual follow-up (matching web app)
		if self.history and len(self.history) > 0:
			last_request = self.history[-1].get("question", "")
			contextualized_followup = f"Based on the previous research request: '{last_request}', {q}"
			self._run_question(contextualized_followup)
		else:
			self._run_question(q)
		
		self.follow_edit.clear()


class _FuncRunnable(QtCore.QRunnable):
	def __init__(self, fn):
		super().__init__()
		self.fn = fn
	def run(self):
		self.fn()


if __name__ == "__main__":
	app = QtWidgets.QApplication([])
	w = MainWindow()
	w.show()
	app.exec()
