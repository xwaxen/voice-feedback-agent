#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Read the file
with open('chapter1.txt', 'r', encoding='utf-8') as f:
    content = f.read()

# Find and extract the current section 1.5.6
start_idx = content.find('1.5.6 Chapter 6: Testing, Results & Conclusion')
if start_idx == -1:
    print('Section 1.5.6 not found')
    exit(1)

# Find the end (look for next section or end of file)
end_idx = content.find('\n1.5', start_idx + 10)
if end_idx == -1:
    end_idx = len(content)

# Extract the current section
current_section = content[start_idx:end_idx]

# Define the replacement section - note: maintaining exact same line breaks
new_section = """1.5.6 Chapter 6: Testing and Results
This chapter validates the system against the functional and non-functional requirements defined in
Chapter 3. It begins with the testing methodology, describing the three phases of testing: module-
level testing, integration testing, and end-to-end voice testing, along with the two operational modes
used during evaluation. A comprehensive set of twelve test scenarios is then presented covering
consent handling, response classification, interruption handling, bilingual operation, and Twilio tele
phony integration, with observed outcomes documented for each. The chapter then evaluates system
performance against the non-functional requirement targets, reporting measured values for speech rec
ognition transcription delay, language model classification time, response classification accuracy, and
speech recognition word error rate. A summary section provides an overview of the testing achieve
ments and system readiness for deployment.

1.5.7 Chapter 7: Limitations, Future Directions and Conclusion
This chapter presents a comprehensive assessment of the system's limitations and directions for fu
ture improvement, followed by a final conclusion. It documents seven key limitations including te
lephony provider dependency, Urdu speech recognition accuracy constraints, language model response
latency on CPU-only hardware, multiple models latency accumulation, knowledge base coverage
boundaries, single concurrent session handling, and the absence of automated analytics dashboards.
The chapter then outlines seven future work directions spanning production deployment on SIEHS
infrastructure, concurrent session management, automated feedback analytics, expanded language
support including Sindhi, self-hosted telephony solutions, and automated knowledge base synchroni
zation. The conclusion summarizes the project's achievements, confirming that all nine objectives de
fined in Chapter 1 were successfully achieved. It highlights the system's contribution to improving
emergency healthcare service delivery at SIEHS by automating 70-80% of follow-up calls, thereby in
creasing emergency call response capacity by 68-75%. The conclusion emphasizes the project's align
ment with UN Sustainable Development Goals (SDG 3: Good Health and Well-Being; SDG 9: Indus
try, Innovation and Infrastructure; SDG 10: Reduced Inequality) and positions the work as a practical
foundation for production deployment with concurrent multi-session operation and multilingual sup
port."""

# Replace the current section with the new section
new_content = content[:start_idx] + new_section + content[end_idx:]

# Write back to file
with open('chapter1.txt', 'w', encoding='utf-8') as f:
    f.write(new_content)

print('✓ Chapter 1 report outline updated successfully!')
print('✓ Section 1.5.6: Changed title from "Testing, Results & Conclusion" to "Testing and Results"')
print('✓ Section 1.5.6: Updated content to focus only on testing methodology and results')
print('✓ Section 1.5.7: Added new section for Chapter 7 (Limitations, Future Directions and Conclusion)')
print(f'\nDetails:')
print(f'  - Removed: Section about limitations and future work from chapter 6')
print(f'  - Added: Complete section 1.5.7 with chapter 7 outline')
print(f'  - Terminology updated: ASR → speech recognition, LLM → language model')
