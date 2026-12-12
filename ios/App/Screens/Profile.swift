import AuscultKit
import SwiftUI

/// The family is the heart of the profile: every member has a birth date, so their own model. Face ID, keeping recordings, deleting all.
struct ProfileView: View {
    @Environment(AppModel.self) private var app
    @Environment(AppLock.self) private var lock
    @Environment(Router.self) private var router
    @State private var editing: Editing? = nil
    @State private var askDelete = false
    @State private var askOut = false
    @State private var deleteError: String? = nil
    @State private var server = false

    struct Editing: Identifiable {
        var id: String { person?.id ?? "new" }
        var person: Person?
    }

    var body: some View {
        let profile = app.profile
        ScrollView {
            VStack(spacing: 24) {
                VStack(spacing: 4) {
                    Avatar(name: profile.displayName, size: 80).padding(.bottom, 8)
                    Text(profile.displayName).font(Typo.serif(26))
                    Text(Texts.maskedPhone(profile.user?.phone ?? "")).font(Typo.mono(13)).foregroundStyle(Palette.ink3)
                }
                .padding(.top, 8)

                VStack(spacing: 8) {
                    SectionTitle(text: "Семья")
                    WhiteList {
                        ForEach(profile.people) { p in
                            Button { editing = Editing(person: p) } label: {
                                HStack(spacing: 12) {
                                    Avatar(name: p.name, size: 36, relation: p.relation)
                                    VStack(alignment: .leading, spacing: 1) {
                                        Text(p.isSelf ? "Я" : p.name).font(Typo.sans(16)).foregroundStyle(Palette.ink)
                                        Text("\(p.age) · \(Texts.birth(p))").font(Typo.small).foregroundStyle(Palette.ink3)
                                    }
                                    Spacer()
                                    ModelTag(person: p)
                                }
                                .padding(.horizontal, 16).padding(.vertical, 10).frame(minHeight: 56).contentShape(Rectangle())
                            }
                            Divider1()
                        }
                        Button { editing = Editing(person: nil) } label: {
                            ListRow(icon: "plus", tint: Palette.brand, title: "Добавить близкого") { EmptyView() }
                        }
                    }
                }

                VStack(spacing: 8) {
                    SectionTitle(text: "Безопасность и данные")
                    WhiteList {
                        ListRow(icon: "faceid", title: "Вход по Face ID") {
                            Toggle("", isOn: Binding(get: { lock.enabled }, set: { on in Task { await lock.setEnabled(on) } }))
                                .labelsHidden().tint(Palette.ok).disabled(!AppLock.available)
                        }
                        Divider1()
                        ListRow(icon: "waveform", title: "Хранить записи", subtitle: "чтобы переслушать и перепроверить") {
                            Toggle("", isOn: Binding(get: { profile.user?.keepAudio ?? false }, set: { on in Task { await profile.setKeepAudio(on) } }))
                                .labelsHidden().tint(Palette.ok)
                        }
                        Divider1()
                        Button { router.path.append(.about) } label: {
                            ListRow(icon: "info.circle", title: "О системе и точности") { Image(systemName: "chevron.right").foregroundStyle(Palette.ink3) }
                        }
                    }
                }

                VStack(spacing: 8) {
                    SectionTitle(text: "Документы")
                    WhiteList {
                        Button { router.path.append(.legal(Legal.terms.id)) } label: {
                            ListRow(icon: "doc.text", title: Legal.terms.title) { Image(systemName: "chevron.right").foregroundStyle(Palette.ink3) }
                        }
                        Divider1()
                        Button { router.path.append(.legal(Legal.privacy.id)) } label: {
                            ListRow(icon: "lock.shield", title: Legal.privacy.title,
                                    subtitle: profile.user?.consent.map { "согласие дано, версия \($0)" }) {
                                Image(systemName: "chevron.right").foregroundStyle(Palette.ink3)
                            }
                        }
                        Divider1()
                        Button { server = true } label: {
                            ListRow(icon: "server.rack", title: "Сервер", subtitle: ServerURL.label(ServerAddress.current)) {
                                Image(systemName: "chevron.right").foregroundStyle(Palette.ink3)
                            }
                        }
                    }
                }

                WhiteList {
                    Button { askOut = true } label: { ListRow(icon: "rectangle.portrait.and.arrow.right", title: "Выйти") { EmptyView() } }
                    Divider1()
                    Button { askDelete = true } label: {
                        ListRow(icon: "trash", tint: Palette.urgent, title: "Удалить аккаунт и все данные",
                                subtitle: "записи, проверки, семья — без возврата") { EmptyView() }
                    }
                }
                if let e = profile.error ?? deleteError { Text(e).font(Typo.small).foregroundStyle(Palette.urgent) }
                Text("Tyńda \(AppInfo.version)").font(Typo.small).foregroundStyle(Palette.ink3)
            }
            .padding(.horizontal, 20).padding(.bottom, 40)
        }
        .background(Palette.paper.ignoresSafeArea())
        .navigationTitle("Профиль")
        .navigationBarTitleDisplayMode(.inline)
        .task { await profile.refresh() }
        .sheet(item: $editing) { e in PersonEditor(person: e.person).presentationDetents([.medium, .large]) }
        .sheet(isPresented: $server) { ServerSheet {} }
        .confirmationDialog("Выйти из аккаунта?", isPresented: $askOut, titleVisibility: .visible) {
            Button("Выйти", role: .destructive) { Task { await app.signOut() } }
        }
        .alert("Удалить всё?", isPresented: $askDelete) {
            Button("Удалить навсегда", role: .destructive) { Task { deleteError = await app.deleteAccount() } }
            Button("Отмена", role: .cancel) {}
        } message: {
            Text("Аккаунт, семья, чаты, результаты и сохранённые записи будут удалены с сервера. Вернуть их нельзя.")
        }
    }
}

/// Adding or correcting a family member. The birth month matters for children under three: it decides whether the check is possible.
struct PersonEditor: View {
    @Environment(AppModel.self) private var app
    @Environment(\.dismiss) private var dismiss
    let person: Person?
    @State private var name = ""
    @State private var relation = "child"
    @State private var year = Calendar.current.component(.year, from: Date()) - 5
    @State private var month = 1
    @State private var monthKnown = true
    @State private var askRemove = false
    @State private var busy = false

    private let months = ["январь", "февраль", "март", "апрель", "май", "июнь", "июль", "август", "сентябрь", "октябрь", "ноябрь", "декабрь"]
    private var thisYear: Int { Calendar.current.component(.year, from: Date()) }

    var body: some View {
        NavigationStack {
            Form {
                Section {
                    TextField("Имя", text: $name).font(Typo.sans(16))
                    Picker("Кто это", selection: $relation) {
                        Text("Я").tag("self")
                        Text("Ребёнок").tag("child")
                        Text("Другой близкий").tag("other")
                    }
                }
                Section {
                    Picker("Год рождения", selection: $year) {
                        ForEach((thisYear - 110...thisYear).reversed(), id: \.self) { Text(String($0)).tag($0) }
                    }
                    Toggle("Знаю месяц", isOn: $monthKnown)
                    if monthKnown {
                        Picker("Месяц", selection: $month) { ForEach(1...12, id: \.self) { Text(months[$0 - 1]).tag($0) } }
                    }
                } footer: {
                    Text(note).font(Typo.small)
                }
                if person != nil {
                    Section { Button("Убрать из семьи", role: .destructive) { askRemove = true } }
                }
                if let e = app.profile.error { Section { Text(e).foregroundStyle(Palette.urgent) } }
            }
            .scrollContentBackground(.hidden)
            .background(Palette.paper)
            .navigationTitle(person == nil ? "Новый близкий" : "Изменить")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) { Button("Отмена") { dismiss() } }
                ToolbarItem(placement: .confirmationAction) {
                    Button("Сохранить") { Task { await save() } }.disabled(name.trimmingCharacters(in: .whitespaces).isEmpty || busy)
                }
            }
            .confirmationDialog("Убрать \(person?.name ?? "")?", isPresented: $askRemove, titleVisibility: .visible) {
                Button("Убрать", role: .destructive) { Task { if let p = person { await app.profile.remove(p.id) }; dismiss() } }
            } message: { Text("Прошлые проверки останутся в истории.") }
        }
        .onAppear {
            guard let p = person else { return }
            name = p.name
            relation = p.relation
            year = p.birthYear
            monthKnown = p.birthMonth != nil
            month = p.birthMonth ?? 1
        }
    }

    private var note: String {
        let age = thisYear - year
        if age < 3 && !monthKnown { return "Для детей младше трёх лет нужен месяц: проверка возможна с 3 месяцев." }
        if age < 18 { return "Слушает детская модель (3 месяца – 17 лет)." }
        return age < 40 ? "Слушает взрослая модель. До 40 лет её ответ ориентировочный." : "Слушает взрослая модель."
    }

    private func save() async {
        busy = true
        defer { busy = false }
        let draft = PersonDraft(name: name.trimmingCharacters(in: .whitespaces), relation: relation, birthYear: year, birthMonth: monthKnown ? month : nil)
        if await app.profile.save(draft, id: person?.id) { dismiss() }
    }
}
