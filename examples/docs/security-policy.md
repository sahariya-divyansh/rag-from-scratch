# Information Security Policy

This policy protects Kestrel Dynamics' customers, employees and intellectual property. Every employee and contractor with access to company systems must follow it. The Security team reviews the policy once a year.

## Accounts and passwords

Passwords must be at least 14 characters long. Use the company password manager to generate and store them; never reuse a password across services.

Multi-factor authentication (MFA) is required on every company account. Hardware security keys are mandatory for administrators and for anyone with access to production systems. SMS codes are not accepted as a second factor.

Accounts are disabled automatically after 90 days without a login. Shared accounts are not allowed, with the exception of approved service accounts, which must have a named owner.

## Devices

Company laptops must have full-disk encryption enabled and must lock the screen after 5 minutes of inactivity. Operating system security updates must be installed within 14 days of release.

Personal devices may be used for email and chat only if they are enrolled in device management. Customer data must never be stored on a personal device.

A lost or stolen device must be reported to the Security team within 1 hour, so that it can be wiped remotely.

## Data classification

All company data falls into one of four classes:

- Public: information meant for anyone, such as marketing pages and published manuals.
- Internal: day-to-day business information, such as meeting notes and internal wikis.
- Confidential: information that would harm the company or a customer if leaked, such as contracts, flight logs and customer survey data.
- Restricted: the most sensitive data, such as source code for the flight controller, encryption keys and personal data of employees.

Restricted data may only be shared with people who have been explicitly granted access, and must be encrypted both at rest and in transit.

## Access control

Access follows the principle of least privilege: people get the access they need for their job, and nothing more. Managers review the access of their team every quarter. When someone leaves the company, all of their access is revoked on their last working day.

## Reporting incidents

If you suspect a security incident, such as a phishing email you clicked, malware, or data sent to the wrong person, report it immediately to security@kestreldynamics.example or in the #security-incidents chat channel. You will never be punished for reporting a mistake in good faith.

## Training

All employees complete security awareness training during their first week and then once a year. The Security team runs simulated phishing campaigns every month. Employees who fail two simulations in a row are asked to repeat the training.
